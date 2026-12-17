"""Own only this experiment and any missing read-only inputs it starts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import rclpy
from core import Settings


ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent


def open_lock(path):
    handle=path.open('a')
    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close();raise RuntimeError(f'Already in use: {path.name}')from None
    return handle


def port_free(port):
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM)as probe:
        try:probe.bind(('0.0.0.0',port));return True
        except OSError:return False


def lock_in_use(path):
    with path.open('a')as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        fcntl.flock(handle,fcntl.LOCK_UN)
        return False


def stop_children(children):
    for child in reversed(children):
        if child.poll()is not None:continue
        try:os.killpg(child.pid,signal.SIGINT)
        except ProcessLookupError:continue
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=3)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()


def main():
    parser=argparse.ArgumentParser(description='Independent MORAI Camera-5 center following test')
    parser.add_argument('--drive',action='store_true',help='Allow simulator output; S or start service still required')
    parser.add_argument('--camera-id',type=int,choices=[5],default=5)
    parser.add_argument('--no-window',action='store_true')
    parser.add_argument('--reuse-only',action='store_true',help='Only subscribe to existing inputs')
    parser.add_argument('--speed-kmh',type=float,default=60.)
    parser.add_argument('--duration-s',type=float,default=120.)
    parser.add_argument('--distance-m',type=float,default=500.)
    args=parser.parse_args()
    try:Settings(speed_kmh=args.speed_kmh,camera_id=args.camera_id).validate()
    except ValueError as error:parser.error(str(error))
    if not 1<=args.duration_s<=600 or not 1<=args.distance_m<=3000:
        parser.error('duration-s: 1..600, distance-m: 1..3000')
    locks=[];children=[];node=None;initialized=False;record=ROOT/'.camera1_center_test.pid'
    logdir=HERE/'logs'/time.strftime('%Y%m%d_%H%M%S');logdir.mkdir(parents=True,exist_ok=True)
    streams=[]
    try:
        locks.append(open_lock(ROOT/'.camera1_center_test.lock'))
        if args.drive:
            try:locks.append(open_lock(ROOT/'.navigation.lock'))
            except RuntimeError:
                raise RuntimeError('기존 주행 스택이 실행 중입니다. ./stop_map_obstacles.sh로 종료한 뒤 --drive를 실행하세요.')from None
        record.write_text(json.dumps(dict(pid=os.getpid(),start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().split()[21])))
        fds=tuple(h.fileno()for h in locks)
        def spawn(name,command):
            stream=(logdir/(name+'.log')).open('w');streams.append(stream)
            child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
                start_new_session=True,pass_fds=fds)
            children.append(child);return child
        rclpy.init();initialized=True;node=rclpy.create_node('camera1_test_input_discovery')
        until=time.monotonic()+2
        while time.monotonic()<until:rclpy.spin_once(node,timeout_sec=.05)
        if args.drive and(node.count_publishers('/vehicle/control_cmd')or node.count_publishers('/tunnel_test/control_cmd')):
            raise RuntimeError('다른 제어 명령 발행자가 남아 있습니다. 해당 주행을 먼저 종료하세요.')
        if not args.reuse_only:
            lane_topic='/camera5/lane_detection'
            if not node.count_publishers(lane_topic)and not lock_in_use(ROOT/f'.lane_camera{args.camera_id}.lock'):
                spawn(f'camera{args.camera_id}_inputs',[str(ROOT/'run_lane_roi_far.sh'),f'camera_id:={args.camera_id}']+(['show_window:=false','roi_editor:=false']if args.no_window else []))
            if args.drive and not node.count_publishers('/vehicle/state'):
                if not port_free(9094):raise RuntimeError('UDP 9094 is occupied but /vehicle/state is missing')
                spawn('state_input',['ros2','run','morai_vehicle_interface','vehicle_state_publisher',
                    '--ros-args','-p','publish_tf:=false'])
        common=['--camera-id',str(args.camera_id),'--speed-kmh',str(args.speed_kmh),'--duration-s',str(args.duration_s),
                '--distance-m',str(args.distance_m),'--log-dir',str(logdir)]
        if args.drive:common.extend(['--drive','--lease-fd',str(locks[-1].fileno())])
        if args.no_window:common.append('--no-window')
        spawn('actuator',[sys.executable,str(HERE/'app.py'),'--role','actuator',*common])
        spawn('controller',[sys.executable,str(HERE/'app.py'),'--role','controller',*common])
        print(f'Camera-{args.camera_id} TEST | {"DRIVE READY - S 출발"if args.drive else "PREVIEW - 차량 명령 출력 없음"} | {args.speed_kmh:g} km/h',flush=True)
        print(f'테스트 창: S 출발 / SPACE 정지 / Q 종료. 기록: {logdir}',flush=True)
        while True:
            for child in children:
                if child.poll()is not None:
                    print(f'Test child exited ({child.returncode}); closing owned test processes.',flush=True)
                    return 0 if child.returncode==0 else 1
            time.sleep(.1)
    except KeyboardInterrupt:return 0
    except (RuntimeError,OSError,ValueError)as error:
        print(str(error),file=sys.stderr,flush=True);return 1
    finally:
        stop_children(children)
        if node is not None:node.destroy_node()
        if initialized and rclpy.ok():rclpy.shutdown()
        for stream in streams:stream.close()
        if record.exists():
            try:
                if json.loads(record.read_text()).get('pid')==os.getpid():record.unlink()
            except (OSError,ValueError):pass
        for handle in locks:handle.close()


if __name__=='__main__':raise SystemExit(main())
