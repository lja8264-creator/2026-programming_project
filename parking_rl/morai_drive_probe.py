"""Bounded MORAI-only low-speed identification. Explicitly pauses one verified bridge.

Requires an empty simulator area and stopped road mission, confirmed by operator.
Never shares UDP command ownership. Records raw poses without inventing axle origin.
"""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import time


def phases(validation=False):
    if validation:
        return [('settle',2.,0.,0.,4),('steer_positive',2.,0.,.12,4),('steer_negative',2.,0.,-.12,4),
            ('center',2.,0.,0.,4),('reverse_low',4.,-.4,0.,2),('stop_reverse',3.,0.,0.,2),
            ('reverse_arc',4.,-.4,-.16,2),('stop_reverse_arc',3.,0.,0.,2),
            ('forward_arc',3.,.5,.16,4),('stop_forward',3.,0.,0.,4),
            ('forward_other_arc',3.,.3,-.28,4),('final_stop',3.,0.,0.,4)]
    return [('settle',2.,0.,0.,4),('steer_positive',2.,0.,.15,4),('steer_negative',2.,0.,-.15,4),
        ('center',2.,0.,0.,4),('forward_low',4.,.3,0.,4),('forward_high',3.,.7,0.,4),
        ('coast_stop',4.,0.,0.,4),('left_arc',4.,.4,.2,4),('stop_left',3.,0.,0.,4),
        ('right_arc',4.,.4,-.2,4),('stop_right',3.,0.,0.,4),
        ('reverse_straight',4.,-.3,0.,2),('stop_reverse',3.,0.,0.,2),
        ('reverse_arc',4.,-.3,.2,2),('final_stop',3.,0.,0.,2)]


def run(output,bridge_pid,validation=False,direction_check=False,direction_steer=0.):
    if not math.isfinite(direction_steer) or abs(direction_steer)>math.radians(36.25):raise ValueError('Invalid direction diagnostic steering')
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    from vehicle_state_interface_msgs.msg import CmdAndPoseVel
    from std_msgs.msg import String
    from rosidl_runtime_py.convert import message_to_ordereddict
    from morai_camera.parking_transport import parking_packet
    root=Path(output)
    if root.exists():raise ValueError('Use a new probe output')
    def other_bridges():
        found=[]
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
            try:args=(proc/'cmdline').read_text().split('\0')
            except (FileNotFoundError,PermissionError,ProcessLookupError):continue
            if any(Path(x).name in ('vehicle_command_bridge','parking_mission_node') for x in args):found.append(int(proc.name))
        return found
    if bridge_pid is not None:
        command=Path(f'/proc/{bridge_pid}/cmdline').read_text().split('\0')
        if not any(Path(x).name=='vehicle_command_bridge' for x in command):raise ValueError('PID is not the verified command bridge')
    elif other_bridges():raise ValueError('Road/parking command process exists; do not share command ownership')
    root.mkdir(parents=True);stream=(root/'events.jsonl').open('w');rclpy.init();node=Node('parking_low_speed_calibration_probe')
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);state=None;telemetry=None;state_rx=telemetry_rx=0.;paused=False
    last_gear=4;origin=None;error=None;sends=0;counts=dict(state=0,telemetry=0);phase='preflight';resumed=False
    def record(kind,data):
        stream.write(json.dumps(dict(kind=kind,host_ros_ns=node.get_clock().now().nanoseconds,
            monotonic_ns=time.monotonic_ns(),phase=phase,data=data),allow_nan=False)+'\n');stream.flush()
    def on_state(msg):
        nonlocal state,state_rx
        state=msg;state_rx=time.monotonic();counts['state']+=1;record('state',message_to_ordereddict(msg))
    def on_telemetry(msg):
        nonlocal telemetry,telemetry_rx
        try:d=json.loads(msg.data)
        except ValueError:return
        telemetry=d;telemetry_rx=time.monotonic();counts['telemetry']+=1;record('telemetry',d)
    qos=QoSProfile(depth=256,reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(CmdAndPoseVel,'/vehicle/state',on_state,qos)
    node.create_subscription(String,'/vehicle/parking_telemetry',on_telemetry,qos)
    def spin(seconds=.01):rclpy.spin_once(node,timeout_sec=seconds)
    def healthy():
        if state is None or telemetry is None:return False
        now=time.monotonic();stamp=state.header.stamp.sec+state.header.stamp.nanosec/1e9
        age=node.get_clock().now().nanoseconds/1e9-stamp
        if not (now-state_rx<=.25 and now-telemetry_rx<=.25 and 0<=age<=.25 and state.status==state.VALID):return False
        if telemetry.get('packet_length')!=245 or 'front_steer_angle_deg_raw' not in telemetry:return False
        if not all(math.isfinite(x) for x in [state.pose.position.x,state.pose.position.y,state.twist.linear.x,telemetry['front_steer_angle_deg_raw']]):return False
        return True
    def send(speed=0.,steer=0.,gear=None,stop=False):
        nonlocal sends,last_gear
        gear=last_gear if gear is None else gear
        packet=parking_packet(abs(speed),steer,gear,stop,245,speed_limit_mps=.8)
        sock.sendto(packet,('127.0.0.1',9093));sends+=1;last_gear=gear
        record('command',dict(target_speed=0. if stop else speed,target_steer=steer,wire_gear=gear,stop=stop,
            longitudinal_mode='brake' if stop else 'velocity',packet_hex=packet.hex()))
    def shift(gear):
        nonlocal phase
        if telemetry['gear']==gear:return
        deadline=time.monotonic()+2.
        while abs(state.twist.linear.x)>.025:
            if not healthy() or time.monotonic()>deadline:raise RuntimeError('Cannot stop before gear shift')
            send(0.,0.,last_gear,stop=True);spin(.04)
        while telemetry['gear']!=gear:
            if not healthy() or time.monotonic()>deadline:raise RuntimeError('Gear acknowledgement timeout')
            send(0.,0.,gear,stop=True);spin(.04)
    def interrupt(*_):raise KeyboardInterrupt('Probe interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    try:
        deadline=time.monotonic()+8.
        while not healthy():
            if time.monotonic()>deadline:raise RuntimeError('No fresh state plus measured steering')
            spin(.05)
        if abs(state.twist.linear.x)>.025:raise RuntimeError('Vehicle must be stopped before probe')
        if telemetry.get('gear') not in (1,2,3,4):raise RuntimeError('Need confirmed P/R/N/D gear feedback')
        last_gear=telemetry['gear'];initial_gear=last_gear;origin=(state.pose.position.x,state.pose.position.y);map_id=state.map_id
        # Suspend only this process; the ROS launch cannot respawn a live paused process.
        if bridge_pid is not None:os.kill(bridge_pid,signal.SIGSTOP);paused=True
        record('ownership',dict(paused_bridge_pid=bridge_pid))
        plan=[('settle_brake',1.,0.,0.,initial_gear),('reverse_settle',1.,0.,direction_steer,2),('reverse_direction',2.,-.10,direction_steer,2),('stop_reverse',1.,0.,direction_steer,2)] if direction_check else phases(validation)
        for phase,duration,speed,angle,gear in plan:
            shift(gear);start=time.monotonic();next_send=0.
            next_ownership_check=0.
            while time.monotonic()-start<duration:
                spin(.005)
                if time.monotonic()>=next_ownership_check:
                    if any(pid!=bridge_pid for pid in other_bridges()):raise RuntimeError('A competing command bridge started')
                    next_ownership_check=time.monotonic()+.25
                if not healthy():raise RuntimeError('Stale/invalid state or steering feedback')
                if state.map_id!=map_id:raise RuntimeError('Map changed')
                if abs(state.twist.linear.x)>(.25 if direction_check else 1.2):raise RuntimeError('Observed speed exceeds probe limit')
                if math.hypot(state.pose.position.x-origin[0],state.pose.position.y-origin[1])>(.30 if direction_check else 7.):
                    raise RuntimeError('Displacement exceeds probe limit')
                if time.monotonic()>=next_send:send(speed,angle,gear,stop=direction_check and abs(speed)<1e-9);next_send=time.monotonic()+.05
            if any(pid!=bridge_pid for pid in other_bridges()):raise RuntimeError('A competing command bridge started')
        phase='restore_initial_gear';shift(initial_gear)
    except BaseException as exc:
        error=str(exc);record('error',dict(error=error))
    finally:
        phase='shutdown_stop'
        if origin is not None:
            for _ in range(12):
                try:send(0.,0.,last_gear,stop=True);spin(.025)
                except Exception:break
            if paused:
                try:os.kill(bridge_pid,signal.SIGCONT);resumed=True
                except ProcessLookupError:pass
        sock.close();node.destroy_node();rclpy.shutdown();stream.close()
        summary=dict(error=error,completed=error is None,commands=sends,**counts,bridge_was_paused=paused,bridge_resumed=resumed,split='validation' if validation else 'identification',
            direction_check=direction_check,direction_steer_rad=direction_steer,source_pose_reference='UNCONFIRMED',steering_sign='RAW_PENDING_VALIDATION',control_mode='velocity_except_emergency_brake',
            geometry_from_feedback=telemetry,calibration_applied=False)
        (root/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
    if error:raise RuntimeError(error)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    own=p.add_mutually_exclusive_group(required=True);own.add_argument('--bridge-pid',type=int);own.add_argument('--no-road-bridge',action='store_true')
    p.add_argument('--validation',action='store_true');p.add_argument('--direction-check',action='store_true',help='2s straight reverse at 0.10m/s, max 0.30m displacement and 0.25m/s measured speed')
    p.add_argument('--direction-steer',type=float,default=0.)
    a=p.parse_args();run(a.output,a.bridge_pid,a.validation,a.direction_check,a.direction_steer)


if __name__=='__main__':main()
