import argparse
from pathlib import Path
import socket
import select
import time
import json

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from sign_output import SignOutput,kernel_stamp,TIMESTAMPNS
from box_selection import keep_best_nonoverlapping
from traffic_output import TrafficOutput


# ========================================
# 1. 설정
# ========================================

parser = argparse.ArgumentParser(description="MORAI 신호등·표지판 통합 인식")
parser.add_argument('--port', type=int, default=9202)
parser.add_argument('--sign-output-port',type=int,default=9211)
parser.add_argument('--check', action='store_true', help='모델 두 개의 로딩/추론만 확인')
parser.add_argument('--audit-dir',default='',help='겹침 제거 검증 기록 저장 경로')
args = parser.parse_args()
if not 1 <= args.port <= 65535 or args.port in (9093, 9094):
    parser.error('유효한 카메라 포트를 지정하세요. 차량 제어/상태 포트는 사용할 수 없습니다.')
if not 1024<=args.sign_output_port<=65535 or args.sign_output_port in (args.port,9093,9094,7505,7605):
    parser.error('표지판 결과용 독립 포트를 지정하세요.')
ROOT = Path(__file__).resolve().parent
UDP_IP = "0.0.0.0"
UDP_PORT = args.port
HEADER_SIZE = 19

MODEL_PATH = str(ROOT / "models/traffic_light_best.pt")

CONFIDENCE = 0.35
IMAGE_SIZE = 960

MAX_FRAME_SIZE = 10 * 1024 * 1024
PACKET_TIMEOUT = 0.5

WINDOW_NAME = "LABELING FINAL"

CLASS_COLORS = {
    0: (0, 0, 255),      # red
    1: (0, 255, 255),    # yellow
    2: (0, 255, 0),      # green
    3: (255, 255, 0),    # left_only
    4: (255, 0, 255),    # left_and_green
    5: (0, 165, 255),    # red_yellow
}


# ========================================
# 2. YOLO 모델 로드
# ========================================

print("[모델 로딩 중]", flush=True)

model = YOLO(MODEL_PATH)

CLASS_NAMES = model.names

sign_model = YOLO(
    str(ROOT / "models/sign_best.pt")
)


DEVICE = 0 if torch.cuda.is_available() else "cpu"

print(f"[모델] {MODEL_PATH}", flush=True)
print(f"[클래스] {CLASS_NAMES}", flush=True)
print(f"[장치] {DEVICE}", flush=True)
print(f"[표지판 모델] {sign_model.names}", flush=True)


# ========================================
# 3. UDP 카메라 연결
# ========================================

if args.check:
    sample = np.zeros((480, 640, 3), dtype=np.uint8)
    for detector in (model, sign_model):
        detector.predict(sample, imgsz=640, device=DEVICE, verbose=False)
    print("[검사 완료] 신호등·표지판 모델 로딩 및 추론 정상", flush=True)
    raise SystemExit(0)

sock = socket.socket(
    socket.AF_INET,
    socket.SOCK_DGRAM
)

sock.setsockopt(
    socket.SOL_SOCKET,
    socket.SO_RCVBUF,
    8 * 1024 * 1024
)
sock.setsockopt(socket.SOL_SOCKET,TIMESTAMPNS,1)
sign_output=SignOutput(args.sign_output_port)
traffic_output=TrafficOutput()

sock.bind((UDP_IP, UDP_PORT))
sock.settimeout(0.1)

print(
    f"[UDP] 포트 {UDP_PORT} 수신 대기 중...",
    flush=True
)


# ========================================
# 4. 화면 생성
# ========================================

cv2.namedWindow(
    WINDOW_NAME,
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    WINDOW_NAME,
    800,
    450
)


# ========================================
# 5. UDP 패킷 조립 변수
# ========================================

current_frame_id = None
expected_packet = 0

frame_buffer = bytearray()

last_packet_time = time.monotonic()
last_frame_stamp_s=0.


# ========================================
# 6. UDP 이미지 수신
# ========================================

def receive_frame():

    global current_frame_id
    global expected_packet
    global frame_buffer
    global last_packet_time
    global last_frame_stamp_s

    try:
        data, ancillary, flags, _ = sock.recvmsg(65535,socket.CMSG_SPACE(16))
        if flags&(socket.MSG_TRUNC|socket.MSG_CTRUNC):return None
        received_stamp=kernel_stamp(ancillary)

    except socket.timeout:
        return None

    if len(data) < HEADER_SIZE:
        return None

    if data[:3] != b"MOR":
        return None

    frame_id = data[3:11]
    packet_id = data[11]

    payload_length = int.from_bytes(
        data[15:17],
        "little"
    )

    if not (
        0 < payload_length <= len(data) - HEADER_SIZE
    ):
        return None

    payload = data[
        HEADER_SIZE:
        HEADER_SIZE + payload_length
    ]

    now = time.monotonic()

    # 일정 시간 패킷이 없으면 초기화
    if now - last_packet_time > PACKET_TIMEOUT:

        current_frame_id = None
        expected_packet = 0
        frame_buffer.clear()

    last_packet_time = now

    # 첫 번째 패킷
    if packet_id == 0:
        last_frame_stamp_s=received_stamp

        frame_buffer.clear()

        if not payload.startswith(b"\xff\xd8"):
            current_frame_id = None
            expected_packet = 0
            return None

        current_frame_id = frame_id
        expected_packet = 1

        frame_buffer.extend(payload)

    # 두 번째 이후 패킷
    else:

        if current_frame_id != frame_id:
            return None

        if packet_id != expected_packet:

            current_frame_id = None
            expected_packet = 0
            frame_buffer.clear()

            return None

        frame_buffer.extend(payload)

        expected_packet += 1

    # 비정상적인 데이터 크기 방지
    if len(frame_buffer) > MAX_FRAME_SIZE:

        current_frame_id = None
        expected_packet = 0
        frame_buffer.clear()

        return None

    # JPEG 종료 마커 검사
    end = frame_buffer.find(b"\xff\xd9")

    if end == -1:
        return None

    jpg = bytes(
        frame_buffer[:end + 2]
    )

    current_frame_id = None
    expected_packet = 0
    frame_buffer.clear()

    frame = cv2.imdecode(
        np.frombuffer(
            jpg,
            dtype=np.uint8
        ),
        cv2.IMREAD_COLOR
    )

    return frame


# ========================================
# 7. YOLO 신호등 검출
# ========================================

last_print_time = 0


audit_dir=Path(args.audit_dir)if args.audit_dir else None
audit_saved_overlap=False
audit_frame_count=0
if audit_dir is not None:audit_dir.mkdir(parents=True,exist_ok=True)


def detect_signs(frame,stamp):
    results=sign_model.predict(source=frame,imgsz=960,conf=.20,device=DEVICE,verbose=False)
    detections=[]
    for box in results[0].boxes:
        cls=int(box.cls[0].item())
        detections.append(dict(source='sign',class_id=cls,class_name=sign_model.names[cls],
            confidence=float(box.conf[0].item()),box=box.xyxy[0].tolist()))
    return detections


def draw_detection(frame,detection):
    x1,y1,x2,y2=map(int,detection['box'])
    color=CLASS_COLORS.get(detection['class_id'],(255,255,255))if detection['source']=='traffic'else (0,255,255)
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
    cv2.putText(frame,f"{detection['class_name']} {detection['confidence']:.2f}",
        (x1,max(y1-10,20)),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)


def detect_traffic_light(frame,stamp):
    global last_print_time,audit_saved_overlap,audit_frame_count
    traffic_frame=cv2.resize(frame,(640,480))
    results=model.predict(source=traffic_frame,conf=CONFIDENCE,agnostic_nms=True,
        iou=.45,imgsz=640,device=DEVICE,verbose=False)
    # Both models see the untouched input. Select across BOTH result sets
    # in original-image coordinates before drawing or publishing anything.
    candidates=detect_signs(frame,stamp)
    sx=frame.shape[1]/traffic_frame.shape[1];sy=frame.shape[0]/traffic_frame.shape[0]
    for box in results[0].boxes:
        cls=int(box.cls[0].item());x1,y1,x2,y2=box.xyxy[0].tolist()
        candidates.append(dict(source='traffic',class_id=cls,class_name=CLASS_NAMES.get(cls,str(cls)),
            confidence=float(box.conf[0].item()),box=[x1*sx,y1*sy,x2*sx,y2*sy]))
    height,width=frame.shape[:2]
    for detection in candidates:
        x1,y1,x2,y2=detection['box']
        detection['box']=[max(0.,min(width-1.,x1)),max(0.,min(height-1.,y1)),
                          max(0.,min(width-1.,x2)),max(0.,min(height-1.,y2))]
    kept=keep_best_nonoverlapping(candidates)
    removed=len(candidates)-len(kept)
    snapshot=(audit_dir is not None and removed>0 and not audit_saved_overlap)
    original=frame.copy()if snapshot else None
    for detection in kept:draw_detection(frame,detection)
    signs=[dict(class_name=d['class_name'],confidence=d['confidence'],box=list(map(int,d['box'])))
        for d in kept if d['source']=='sign']
    sign_output.publish(signs,stamp,width,height)
    traffic_output.publish(kept,stamp,width,height)
    audit_frame_count+=1
    if audit_dir is not None:
        record=dict(frame_count=audit_frame_count,image_stamp_s=stamp,width=width,height=height,
            raw=candidates,kept=kept,removed=removed)
        temporary=audit_dir/'latest.json.tmp';temporary.write_text(json.dumps(record,allow_nan=False))
        temporary.replace(audit_dir/'latest.json')
        if snapshot:
            before=original.copy()
            for detection in candidates:draw_detection(before,detection)
            cv2.imwrite(str(audit_dir/'overlap_input.png'),original)
            cv2.imwrite(str(audit_dir/'overlap_before.png'),before)
            cv2.imwrite(str(audit_dir/'overlap_after.png'),frame)
            (audit_dir/'overlap_sample.json').write_text(json.dumps(record,indent=2,allow_nan=False))
            audit_saved_overlap=True
    now=time.monotonic()
    if now-last_print_time>=1.:
        signals=[f"{d['class_name']}({d['confidence']:.2f})"for d in kept if d['source']=='traffic']
        print('[신호등 검출] '+', '.join(signals)if signals else '[신호등 미검출]',flush=True)
        if removed:print(f'[겹침 제거] {len(candidates)}개 → {len(kept)}개 (신뢰도 우선)',flush=True)
        last_print_time=now
    return frame


# ========================================
# 8. 실시간 실행
# ========================================

print()
print("====================================")
print("LABELING FINAL - 신호등 + 표지판 통합 인식")
print("====================================")
print("UDP 다중 패킷 조립 활성화")
print("학습된 MORAI 전용 모델 사용")
print("Q : 종료")
print("====================================")

last_frame_time = time.monotonic()
last_wait_print = 0.0

try:

    while True:

        # Consume queued camera packets before inference. A slow prediction
        # must not keep recognizing signs from an old buffered image.
        frame=None;frame_stamp=0.
        for _ in range(512):
            if not select.select([sock],[],[],0.)[0]:break
            newest=receive_frame()
            if newest is not None:frame=newest;frame_stamp=last_frame_stamp_s

        if frame is not None:

            last_frame_time = time.monotonic()

            frame = detect_traffic_light(frame,frame_stamp)

            cv2.imshow(
                WINDOW_NAME,
                frame
            )

        else:

            now = time.monotonic()

            if (
                now - last_frame_time >= 3.0
                and now - last_wait_print >= 3.0
            ):

                print(
                    "[대기] 완성된 카메라 프레임을 "
                    "수신하지 못했습니다.",
                    flush=True
                )

                last_wait_print = now

        # 프레임 수신 여부와 관계없이
        # 화면 이벤트 처리
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

except KeyboardInterrupt:

    print("\n프로그램 종료")

finally:

    sock.close()
    sign_output.close()
    traffic_output.close()

    cv2.destroyAllWindows()
