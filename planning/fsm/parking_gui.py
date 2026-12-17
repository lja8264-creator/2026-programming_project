#!/usr/bin/env python3
"""주차 공간 사용자 확인 GUI (PyQt5 + rclpy, ROS 2 Jazzy).

parking_supervisor.py --require-confirm 과 함께 사용한다.
- /detected_parking_spots (PoseStamped, mgeo_local): 슈퍼바이저가 정차 중 안정적으로 확인한 빈 칸.
- 지도에서 파란 칸 클릭 -> /parking_goal (PoseStamped): 슈퍼바이저가 바로 그 칸으로 RL 주차 실행기를 시작한다.
  ("이 공간에 주차하기" 버튼은 2026-12-17 운영자 요청으로 삭제: 칸 클릭이 곧 주차 실행이다.)
- "다른 공간 찾기"      -> /parking/skip_spot (String, 칸 id): 그 칸과 지금 파란색인 칸을 모두 제외하고 탐색을 계속한다.
  (원 사양의 /ctrl_cmd 대신 사용: 이 환경의 차량 명령은 UDP 송신기가 담당하므로 ROS 명령 토픽을 새로 만들지 않는다.)
- /parking/supervisor_status (String JSON): 모드 변화 로그, 제안 철회 시 버튼 비활성화.

창은 숨긴 채 시작하고, 카메라가 주차장 표지판을 확인하면(status.sign_confirmed) 또는 빈 칸 제안이 오면 자동으로 뜬다.
--show 를 주면 처음부터 띄운다.

창 위쪽 지도는 RViz 와 같은 토픽을 직접 그린다(화면 캡처가 아님: 다른 창에 가려도 정상):
/parking/bay_states(칸 판정 색·라벨·LiDAR 근거점·판정 반경), /vehicle/state(차량), /planning/route(경로),
주차장 통로(configs/v18/morai_lot_main.json)와 주변 MGeo 차선 중심선.

rclpy 는 별도 스레드에서 spin 하고, GUI 갱신은 pyqtSignal 로만 한다.
"""
import json
import math
import sys
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from pathlib import Path
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, RoutePlan
from visualization_msgs.msg import Marker, MarkerArray
from PyQt5.QtCore import QObject, QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QApplication, QHBoxLayout, QPushButton, QSplitter, QTextEdit, QVBoxLayout, QWidget

LOT = Path(__file__).resolve().parents[1] / 'configs/v18/morai_lot_main.json'

MODE_TEXT = {'DRIVE': '주행/탐색', 'PARKING_SIGN_CONFIRMED': '주차 표지 확인', 'WAIT_STOP_TO_PARK': '정차 대기',
             'WAIT_USER_CONFIRM': '사용자 확인 대기', 'PARKING': '주차 실행 중', 'PARKED': '주차 완료',
             'PARK_FAILED': '주차 실패'}
LAP_TEXT = {'RUNNING': '주차장 탐색 주행 (한 바퀴 → 가운데 길)', 'PAUSED': '정차',
            'DONE': '주차장 탐색 주행 완료: 파란 칸을 고르세요', 'PARKING': '선택한 칸으로 주차 실행기에 전달',
            'ENDED': '주차 실행기 종료'}
RL_TEXT = {'LAP_BLOCKED': '탐색 주행 안전 정지(장애물/경계)', 'LAP_WAIT_INPUT': '탐색 주행 입력 대기 정지',
           'AISLE_APPROACH': '목표 칸 앞 통로로 이동 중', 'PARKED_SUCCESS': '주차 완료', 'FAULT': '주차 실행기 오류',
           'ERROR': '주차 실행기 오류', 'SAFE_STOP': '주차 안전 정지'}


class Bridge(QObject):
    spot = pyqtSignal(object)      # PoseStamped
    status = pyqtSignal(dict)
    markers = pyqtSignal(object)   # list of (type, rgba, points, text)
    car = pyqtSignal(object)       # (x, y, yaw, v)
    route = pyqtSignal(object)     # [(x, y)]


def load_background():
    """Lot aisles, every lot bay (id, polygon, RL-selectable) and MGeo centrelines near the lot, mgeo_local."""
    aisles, bays, lines, rot = [], [], [], 0.
    try:
        lot = json.loads(LOT.read_text())
        ox, oy = lot['meta']['world_origin']; yaw = lot['meta']['world_yaw']; c, s_ = math.cos(yaw), math.sin(yaw)
        tf = lambda q: (ox + c * q[0] - s_ * q[1], oy + s_ * q[0] + c * q[1])
        aisles = [[tf(q) for q in a] for a in lot['aisle_polygons'][:5]]
        for b in lot['bays']:
            sel = b['catalog_state'] == 'selectable' and b['parking_style'] in ('perpendicular', 'angled')
            bays.append((b['id'], [tf(q) for q in b['polygon']], sel))
        rot = yaw
    except (OSError, ValueError, KeyError):
        pass
    try:
        from ament_index_python.packages import get_package_share_directory
        links = json.load(open(get_package_share_directory('morai_navigation') + '/maps/katri/link_set.json'))
        pts = [q for a in aisles for q in a]
        if pts:
            x0, y0 = min(q[0] for q in pts) - 60, min(q[1] for q in pts) - 60
            x1, y1 = max(q[0] for q in pts) + 60, max(q[1] for q in pts) + 60
            for l in links:
                ps = [(p[0], p[1]) for p in l['points'] if x0 <= p[0] <= x1 and y0 <= p[1] <= y1]
                if len(ps) > 1: lines.append(ps)
    except Exception:
        pass
    lap = []
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import lot_lap
        lap = [tuple(q) for q in lot_lap.build_lap_path()[0][::4]]
    except Exception:
        pass
    return aisles, bays, lines, lap, rot


def lap_module():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lot_lap
    return lot_lap


def short(bid):
    return bid.replace('angled_', 'A').replace('bay_', 'B')


def inside(poly, x, y):
    n = len(poly); hit = False
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1): hit = not hit
    return hit


class MapView(QWidget):
    """Top-down view centred on the car (lot axes up, mouse wheel zooms).

    Blue: free bays found by the LiDAR judgement (click one to park there). Red: every other bay (occupied,
    not seen free, skipped, or not an RL-parkable bay). Yellow outline: bay offered right now.
    """
    clicked = pyqtSignal(str, bool)   # bay id, parkable (blue)
    changed = pyqtSignal()            # edited lap path re-checked

    def __init__(self):
        super().__init__()
        self.setMinimumSize(420, 380)
        self.aisles, self.bays, self.lines, self.lap, rot = load_background()
        self.c, self.s = math.cos(-rot + math.pi / 2), math.sin(-rot + math.pi / 2)   # lot depth axis up
        self.markers = []; self.car = None; self.route = []; self.offer = None; self.offered_id = None
        self.blue = set(); self.span = 34.; self.lap_on = False; self.road_on = True; self.parking_id = None
        # search-lap path editing: control points (mgeo_local), smoothed preview, problem points, view pan
        self.edit = False; self.ctrl = []; self.edit_path = []; self.bad = []; self.drag = None; self.pan = [0., 0.]
        self.pan_from = None; self.check_error = None
        self.timer = QTimer(self); self.timer.timeout.connect(self.update); self.timer.start(100)

    def view(self, x, y):
        return self.c * x - self.s * y, self.s * x + self.c * y

    def unview(self, x, y):
        return self.c * x + self.s * y, -self.s * x + self.c * y

    def set_markers(self, m): self.markers = m
    def set_car(self, c): self.car = c
    def set_route(self, r): self.route = r

    def frame(self):
        """(centre x, centre y in view frame, pixels per metre)."""
        if self.car is not None: cx, cy = self.view(*self.car[:2])
        elif self.aisles:
            v = [self.view(*q) for a in self.aisles for q in a]
            cx, cy = sum(q[0] for q in v) / len(v), sum(q[1] for q in v) / len(v)
        else: return None
        return cx + self.pan[0], cy + self.pan[1], min(self.width(), self.height()) / self.span

    def wheelEvent(self, e):
        self.span = float(min(160., max(12., self.span * (0.85 if e.angleDelta().y() > 0 else 1 / 0.85))))
        self.update()

    def to_world(self, pos):
        cx, cy, k = self.frame()
        return self.unview(cx + (pos.x() - self.width() / 2) / k, cy - (pos.y() - self.height() / 2) / k)

    def near_ctrl(self, pos, px=12.):
        f = self.frame()
        if f is None or not self.ctrl: return None
        k = f[2]; x, y = self.to_world(pos)
        d = [math.hypot(q[0] - x, q[1] - y) * k for q in self.ctrl]
        i = min(range(len(d)), key=d.__getitem__)
        return i if d[i] <= px else None

    def reshape(self):
        """Re-smooth the edited control points (the check runs on release: it takes ~0.1 s)."""
        lap = lap_module()
        self.edit_path = [tuple(q) for q in lap.smooth_path(self.ctrl)] if len(self.ctrl) > 1 else []

    def recheck(self):
        lap = lap_module()
        self.reshape()
        self.check_error = None
        try: self.bad = [(self.edit_path[i], r) for i, r in lap.check_path_any(self.edit_path)] if len(self.edit_path) > 2 else []
        except Exception as exc:   # could not check: never let an unchecked path be saved
            self.bad = []; self.check_error = str(exc); print('path check failed:', exc, flush=True)
        self.changed.emit()

    def mouseDoubleClickEvent(self, e):
        if not self.edit or self.frame() is None: return
        x, y = self.to_world(e.pos())
        if len(self.ctrl) < 2: self.ctrl.append((x, y)); self.recheck(); return
        # insert on the closest segment between two control points
        best, at = 1e9, len(self.ctrl)
        for i in range(len(self.ctrl) - 1):
            (x1, y1), (x2, y2) = self.ctrl[i], self.ctrl[i + 1]
            vx, vy = x2 - x1, y2 - y1; t = max(0., min(1., ((x - x1) * vx + (y - y1) * vy) / max(vx * vx + vy * vy, 1e-9)))
            d = math.hypot(x1 + t * vx - x, y1 + t * vy - y)
            if d < best: best, at = d, i + 1
        if best > 6.: at = 0 if math.hypot(x - self.ctrl[0][0], y - self.ctrl[0][1]) < math.hypot(x - self.ctrl[-1][0], y - self.ctrl[-1][1]) else len(self.ctrl)
        self.ctrl.insert(at, (x, y)); self.recheck()

    def mouseMoveEvent(self, e):
        if not self.edit or self.frame() is None: return
        if self.drag is not None:
            self.ctrl[self.drag] = self.to_world(e.pos()); self.reshape(); self.update()
        elif self.pan_from is not None:
            k = self.frame()[2]; p0, pan0 = self.pan_from
            self.pan = [pan0[0] - (e.pos().x() - p0.x()) / k, pan0[1] + (e.pos().y() - p0.y()) / k]; self.update()

    def mouseReleaseEvent(self, e):
        if self.drag is not None: self.drag = None; self.recheck()
        self.pan_from = None

    def mousePressEvent(self, e):
        f = self.frame()
        if f is None: return
        if self.edit:
            i = self.near_ctrl(e.pos())
            if e.button() == Qt.RightButton:
                if i is not None and len(self.ctrl) > 3: del self.ctrl[i]; self.recheck()
                return
            if i is not None: self.drag = i
            else: self.pan_from = (e.pos(), list(self.pan))
            return
        cx, cy, k = f
        vx = cx + (e.pos().x() - self.width() / 2) / k; vy = cy - (e.pos().y() - self.height() / 2) / k
        x, y = self.unview(vx, vy)
        for bid, poly, sel in self.bays:
            if inside(poly, x, y):
                self.clicked.emit(bid, sel and bid in self.blue); return

    def paintEvent(self, _):
        g = QPainter(self); g.setRenderHint(QPainter.Antialiasing)
        g.fillRect(self.rect(), QColor(30, 32, 36))
        f = self.frame()
        if f is None:
            g.setPen(QColor(200, 200, 200)); g.drawText(self.rect(), Qt.AlignCenter, '차량 위치 대기'); return
        cx, cy, k = f
        def P(x, y):
            x, y = self.view(x, y)
            return QPointF(self.width() / 2 + (x - cx) * k, self.height() / 2 - (y - cy) * k)
        g.setPen(Qt.NoPen); g.setBrush(QColor(58, 62, 70))
        for a in self.aisles: g.drawPolygon(QPolygonF([P(*q) for q in a]))
        g.setBrush(Qt.NoBrush); g.setPen(QPen(QColor(90, 95, 105), 1))
        for l in self.lines: g.drawPolyline(QPolygonF([P(*q) for q in l]))
        if self.lap_on and len(self.lap) > 1:
            g.setPen(QPen(QColor(40, 200, 70), 2, Qt.DashLine)); g.drawPolyline(QPolygonF([P(*q) for q in self.lap]))
        elif self.road_on and len(self.route) > 1:
            g.setPen(QPen(QColor(40, 220, 60), 2)); g.drawPolyline(QPolygonF([P(*q) for q in self.route]))
        # LiDAR evidence points and the judging range from the supervisor
        for ns, typ, (r, gr, bl, al), pts, text in self.markers:
            col = QColor.fromRgbF(r, gr, bl, al)
            if typ == Marker.POINTS:
                g.setPen(QPen(col, 2))
                for q in pts: g.drawPoint(P(*q))
            elif ns == 'parking_judge_range' and len(pts) > 1:
                g.setPen(QPen(col, 1)); g.drawPolyline(QPolygonF([P(*q) for q in pts]))
        g.setFont(QFont('Sans', max(7, min(12, int(k * .55)))))
        for bid, poly, sel in self.bays:
            blue = sel and bid in self.blue
            fill = QColor(30, 110, 255, 150) if blue else QColor(220, 40, 40, 70)
            edge = QColor(80, 150, 255) if blue else QColor(230, 60, 60)
            g.setBrush(fill); g.setPen(QPen(edge, 1.5))
            if bid == self.offered_id or bid == self.parking_id:
                g.setPen(QPen(QColor(255, 210, 0), 3))
            q = QPolygonF([P(*v) for v in poly]); g.drawPolygon(q)
            if sel:
                c_ = q.boundingRect().center(); g.setPen(QColor(240, 240, 240))
                g.drawText(QRectF(c_.x() - 30, c_.y() - 8, 60, 16), Qt.AlignCenter, short(bid))
        g.setBrush(Qt.NoBrush)
        if self.edit:
            if len(self.edit_path) > 1:
                g.setPen(QPen(QColor(60, 230, 90), 2)); g.drawPolyline(QPolygonF([P(*q) for q in self.edit_path]))
            g.setPen(Qt.NoPen); g.setBrush(QColor(255, 40, 40))
            for q, _r in self.bad[::2]: g.drawEllipse(P(*q), 4, 4)
            for i, q in enumerate(self.ctrl):
                g.setBrush(QColor(255, 255, 255) if i == 0 else (QColor(255, 80, 200) if i == len(self.ctrl) - 1 else QColor(255, 160, 30)))
                g.setPen(QPen(QColor(0, 0, 0), 1)); g.drawEllipse(P(*q), 5, 5)
            g.setBrush(Qt.NoBrush)
        if self.car is not None:
            x, y, yaw, v = self.car; c, s_ = math.cos(yaw), math.sin(yaw)
            body = [(3.58, .91), (3.58, -.91), (-.89, -.91), (-.89, .91)]   # rear axle reference
            g.setPen(QPen(QColor(0, 0, 0), 1)); g.setBrush(QColor(0, 220, 230))
            g.drawPolygon(QPolygonF([P(x + c * a - s_ * b_, y + s_ * a + c * b_) for a, b_ in body]))
            g.setBrush(QColor(255, 255, 255)); g.drawEllipse(P(x + c * 3.2, y + s_ * 3.2), 3, 3)
        g.setPen(QColor(230, 230, 230)); g.setBrush(Qt.NoBrush)
        if self.edit:
            nb = len({r for _, r in self.bad}) and len(self.bad)
            g.drawText(8, 18, '경로 편집: 점 끌기 = 이동, 더블클릭 = 점 추가, 우클릭 = 점 삭제, 빈 곳 끌기 = 화면 이동, 휠 = 확대/축소')
            g.drawText(8, 36, '흰 점 = 출발, 분홍 점 = 끝' + (f'   빨간 점 = 문제 {nb}곳 (급회전/칸·경계 침범): 저장 불가' if nb else '   문제 없음: 저장 가능'))
        else:
            g.drawText(8, 18, (f'{self.car[3] * 3.6:4.1f} km/h' if self.car else '') + '   파란 칸 클릭 = 그 칸에 주차, 휠 = 확대/축소')


class ParkingGuiNode(Node):
    def __init__(self, bridge):
        super().__init__('parking_gui')
        self.bridge = bridge
        self.create_subscription(PoseStamped, '/detected_parking_spots', lambda m: bridge.spot.emit(m), 10)
        self.create_subscription(String, '/parking/supervisor_status', self.on_status, 10)
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(MarkerArray, '/parking/bay_states', self.on_markers, latch)
        self.create_subscription(RoutePlan, '/planning/route', self.on_route, latch)
        self.create_subscription(CmdAndPoseVel, '/vehicle/state', self.on_state,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.state_t = 0.
        self.goal_pub = self.create_publisher(PoseStamped, '/parking_goal', 10)
        self.skip_pub = self.create_publisher(String, '/parking/skip_spot', 10)

    def on_status(self, msg):
        try: self.bridge.status.emit(json.loads(msg.data))
        except ValueError: pass

    def on_markers(self, msg):
        out = []
        for m in msg.markers:
            if m.action != Marker.ADD: continue
            pts = [(p.x, p.y) for p in m.points] if m.type != Marker.TEXT_VIEW_FACING else [(m.pose.position.x, m.pose.position.y)]
            out.append((m.ns, m.type, (m.color.r, m.color.g, m.color.b, m.color.a), pts, m.text))
        self.bridge.markers.emit(out)

    def on_route(self, msg):
        pts = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        self.bridge.route.emit(pts[::max(1, len(pts) // 1500)])

    def on_state(self, msg):
        now = time.monotonic()
        if msg.status != CmdAndPoseVel.VALID or now - self.state_t < .1: return   # 10 Hz is enough to draw
        self.state_t = now; q = msg.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.bridge.car.emit((msg.pose.position.x, msg.pose.position.y, yaw, msg.twist.linear.x))


class ParkingGui(QWidget):
    def __init__(self, node, bridge):
        super().__init__()
        self.node = node; self.pending = None; self.handled = None; self.handled_at = 0.
        self.offered = None; self.mode = None; self.status_seen = False; self.lap = None; self.sign = False
        self.setWindowTitle('주차 공간 선택')
        self.resize(720, 960)
        self.map = MapView()
        bridge.markers.connect(self.map.set_markers); bridge.car.connect(self.map.set_car)
        bridge.route.connect(self.map.set_route); self.map.clicked.connect(self.on_bay_click)
        self.rl = None
        self.log = QTextEdit(readOnly=True)
        self.skip_btn = QPushButton('다른 공간 찾기', enabled=False)
        split = QSplitter(Qt.Vertical); split.addWidget(self.map); split.addWidget(self.log)
        split.setStretchFactor(0, 3); split.setStretchFactor(1, 1)
        self.edit_btn = QPushButton('주차장 탐색 경로 편집', checkable=True)
        self.save_btn = QPushButton('경로 저장', enabled=False)
        self.reset_btn = QPushButton('기본 경로로', enabled=False)
        row = QHBoxLayout()
        for b_ in (self.edit_btn, self.save_btn, self.reset_btn): row.addWidget(b_)
        self.edit_btn.toggled.connect(self.on_edit); self.save_btn.clicked.connect(self.on_save_path)
        self.reset_btn.clicked.connect(self.on_reset_path); self.map.changed.connect(self.on_path_changed)
        lay = QVBoxLayout(self)
        lay.addLayout(row)
        for w in (split, self.skip_btn): lay.addWidget(w)
        self.skip_btn.setMinimumHeight(44)
        self.skip_btn.clicked.connect(self.on_skip)
        bridge.spot.connect(self.on_spot)
        bridge.status.connect(self.on_status)
        self.write('주차 슈퍼바이저 상태를 기다립니다.')

    def write(self, text):
        self.log.append(f'[{time.strftime("%H:%M:%S")}] {text}')

    def buttons(self, on):
        self.skip_btn.setEnabled(on)

    @staticmethod
    def same(a, b):
        return a is not None and b is not None and math.hypot(a.pose.position.x - b.pose.position.x,
                                                               a.pose.position.y - b.pose.position.y) < .3

    def popup(self):
        if not self.isVisible():
            self.show()
        self.raise_(); self.activateWindow()

    def on_spot(self, msg):
        if self.same(msg, self.pending): self.pending = msg; return   # periodic re-publication of the same offer
        if self.same(msg, self.handled) and time.monotonic() - self.handled_at < 3.: return
        self.pending = msg; self.map.offer = (msg.pose.position.x, msg.pose.position.y)
        p = msg.pose.position
        self.popup()
        self.write(f'빈 주차 공간 발견! 정지해서 기다립니다: 파란 칸을 누르면 바로 주차, "다른 공간 찾기"를 누르면 계속 탐색. '
                   f'({self.offered or "칸"} @ {p.x:.1f}, {p.y:.1f})')
        self.buttons(True)

    def on_status(self, d):
        if not self.status_seen:
            self.status_seen = True
            if not d.get('require_confirm'):
                self.write('경고: 슈퍼바이저가 자동 주차 모드입니다(--require-confirm 없음). 버튼 없이 바로 주차합니다.')
        self.offered = d.get('offered')
        self.map.blue = set(d.get('found_free') or []); self.map.offered_id = self.offered
        self.map.lap_on = d.get('lap') in ('RUNNING', 'PAUSED', 'DONE')
        self.map.road_on = not d.get('lap')   # the road route is meaningless once the lot search has begun
        self.map.parking_id = d.get('target') if d.get('mode') == 'PARKING' else None
        rl = d.get('rl_status')
        if rl != self.rl:
            if rl in RL_TEXT: self.write(f'주차 실행기: {RL_TEXT[rl]}')
            self.rl = rl
        if d.get('sign_confirmed') and not self.sign:
            self.sign = True; self.popup()
            self.write('주차장 표지판 확인: 주차 모드로 들어갑니다.')
        lap = d.get('lap')
        if lap != self.lap:
            if lap: self.write(f'{LAP_TEXT.get(lap, lap)} ({d.get("lap_note") or ""})')
            self.lap = lap
        mode = d.get('mode')
        if mode != self.mode:
            self.write(f'상태: {MODE_TEXT.get(mode, mode)}'
                       + (f' (목표 {d.get("target")})' if mode == 'PARKING' else '')
                       + (f' 결과 {d.get("park_result")}' if mode in ('PARKED', 'PARK_FAILED') else ''))
            self.mode = mode
        if self.pending is not None and mode != 'WAIT_USER_CONFIRM' and self.skip_btn.isEnabled():
            self.write('제안된 공간이 더 이상 비어 있지 않아 제안이 취소되었습니다.')
            self.pending = None; self.map.offer = None; self.buttons(False)

    def done(self):
        self.map.offer = None
        self.handled, self.handled_at, self.pending = self.pending, time.monotonic(), None
        self.buttons(False)

    def on_edit(self, on):
        lap = lap_module()
        self.map.edit = on; self.map.pan = [0., 0.]; self.map.drag = None
        self.save_btn.setEnabled(on); self.reset_btn.setEnabled(on)
        if on:
            user = lap.load_user_points()
            self.map.ctrl = [tuple(q) for q in (user if user is not None else lap.default_control_points())]
            self.map.recheck()
            self.write('탐색 경로 편집: ' + ('저장된 사용자 경로' if user is not None else '기본 경로') + '를 불러왔습니다. '
                       '저장하면 다음 탐색 주행부터 적용됩니다.')
        else:
            self.write('탐색 경로 편집 종료 (저장하지 않은 변경은 버립니다).')
        self.map.update()

    def on_path_changed(self):
        self.save_btn.setEnabled(self.map.edit and not self.map.bad and self.map.check_error is None
                                 and len(self.map.edit_path) > 2)

    def on_save_path(self):
        lap = lap_module()
        self.map.recheck()
        if self.map.check_error is not None:
            self.write(f'저장 안 함: 경로 검사를 실행하지 못했습니다 ({self.map.check_error}).'); return
        if self.map.bad:
            kinds = {r for _, r in self.map.bad}
            self.write('저장 안 함: ' + ', '.join({'turn': '회전이 너무 급함(반경 3 m 미만)', 'body': '차체가 칸이나 주차장 경계에 닿음'}[k] for k in sorted(kinds))
                       + ' (빨간 점). 점을 옮겨 주세요.')
            return
        lap.save_user_points(self.map.ctrl)
        self.map.lap = [tuple(q) for q in lap.build_lap_path()[0][::4]]
        self.write(f'탐색 경로 저장 ({len(self.map.ctrl)}개 점, {len(self.map.edit_path) * .25:.0f} m): 다음 탐색 주행부터 이 경로로 갑니다.')

    def on_reset_path(self):
        lap = lap_module()
        try: lap.USER_PATH.unlink()
        except FileNotFoundError: pass
        self.map.ctrl = [tuple(q) for q in lap.default_control_points()]; self.map.recheck()
        self.map.lap = [tuple(q) for q in lap.build_lap_path()[0][::4]]
        self.write('사용자 경로를 지우고 기본 탐색 경로로 되돌렸습니다.')

    def on_bay_click(self, bid, parkable):
        if not parkable:
            self.write(f'{short(bid)}: 주차 불가 구역입니다 (빨간색). 파란 칸을 눌러 주세요.'); return
        b = next(b for b in self.map.bays if b[0] == bid)
        goal = PoseStamped(); goal.header.frame_id = 'mgeo_local'; goal.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.position.x = sum(q[0] for q in b[1]) / len(b[1]); goal.pose.position.y = sum(q[1] for q in b[1]) / len(b[1])
        goal.pose.orientation.w = 1.
        self.node.goal_pub.publish(goal)
        self.write(f'선택한 공간으로 주차를 시작합니다. ({short(bid)})')
        self.done()

    def on_skip(self):
        if self.pending is None: return
        self.node.skip_pub.publish(String(data=self.offered or ''))
        self.write('지금 파란색 공간을 모두 제외하고, 다른 주차 공간을 탐색합니다.')
        self.done()


def main():
    rclpy.init(args=sys.argv)
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)   # closing only hides: the next sign/offer shows it again
    bridge = Bridge(); node = ParkingGuiNode(bridge)
    ex = SingleThreadedExecutor(); ex.add_node(node)

    def spin():
        try: ex.spin()
        except (ExternalShutdownException, rclpy.executors.ShutdownException): pass
    threading.Thread(target=spin, daemon=True).start()
    gui = ParkingGui(node, bridge)
    if '--show' in sys.argv: gui.show()
    stop = QTimer(); stop.timeout.connect(lambda: rclpy.ok() or app.quit()); stop.start(200)   # Ctrl+C / launch shutdown
    rc = app.exec_()
    ex.shutdown(); node.destroy_node()
    if rclpy.ok(): rclpy.shutdown()
    sys.exit(rc)


if __name__ == '__main__':
    main()
