"""Read-only MORAI/ROS capture. This module never publishes or sends UDP commands."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time

TOPICS={'/vehicle/state':'vehicle_state_interface_msgs/msg/CmdAndPoseVel',
        '/vehicle/parking_telemetry':'std_msgs/msg/String','/safety/status':'std_msgs/msg/String',
        '/safety/safe_control_cmd':'vehicle_state_interface_msgs/msg/VehicleControl',
        '/localization/source_kinematic_state':'nav_msgs/msg/Odometry'}


def dump(path,data):Path(path).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def summary(events):
    counts=Counter();stamps=[];speeds=[];gears=set();steers=[];modes=set();sends=[];dimensions=[]
    for e in events:
        topic=e['topic'];d=e['data'];counts[topic]+=1
        if topic=='/vehicle/state':
            h=d['header']['stamp'];stamps.append(h['sec']+h['nanosec']/1e9);speeds.append(d['twist']['linear']['x'])
        if topic=='/vehicle/parking_telemetry' and isinstance(d,dict):
            if 'gear' in d:gears.add(d['gear'])
            if 'front_steer_angle_deg_raw' in d:steers.append(d['front_steer_angle_deg_raw'])
            if 'length_m' in d:dimensions.append({k:d.get(k) for k in ['length_m','width_m','wheelbase_m','front_overhang_m','rear_overhang_m']})
        if topic=='/safety/status' and isinstance(d,dict):
            modes.add(d.get('longitudinal_mode'))
            if d.get('sent_stamp_s') is not None:sends.append(d['sent_stamp_s'])
    blockers=[]
    if not stamps:blockers.append('NO_VEHICLE_STATE')
    if not steers:blockers.append('NO_MEASURED_STEERING')
    if not sends:blockers.append('NO_ACTUAL_SEND_TELEMETRY')
    if not speeds or max(speeds)-min(speeds)<.5:blockers.append('INSUFFICIENT_SPEED_EXCITATION')
    if not steers or max(steers)-min(steers)<math.degrees(.2):blockers.append('INSUFFICIENT_STEERING_EXCITATION')
    if 'acceleration' in modes:blockers.append('ACCELERATION_MODE_DIFFERS_FROM_PARKING_VELOCITY_MODEL')
    blockers.extend(['POSE_REFERENCE_NOT_CONFIRMED','STEERING_SIGN_NOT_YET_VALIDATED'])
    return dict(topic_counts=dict(counts),state_samples=len(stamps),measured_steering_samples=len(steers),
        signed_speed_range_mps=[min(speeds),max(speeds)] if speeds else None,gears=sorted(gears),
        raw_front_steer_range_deg=[min(steers),max(steers)] if steers else None,
        longitudinal_modes=sorted(x for x in modes if x is not None),actual_send_stamps=len(set(sends)),
        latest_dimensions=dimensions[-1] if dimensions else None,
        state_max_gap_s=max((b-a for a,b in zip(stamps,stamps[1:])),default=None),
        fit_ready=False,fit_blockers=blockers,note='Raw evidence only. Pose reference, signs, command mode and timing must be validated before fitting.')


def capture(output,seconds=30.):
    if not math.isfinite(seconds) or seconds<=0:raise ValueError('Duration must be positive')
    root=Path(output)
    if root.exists():raise ValueError('Preserve captures: use a new output directory')
    root.mkdir(parents=True)
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    from rosidl_runtime_py.utilities import get_message
    from rosidl_runtime_py.convert import message_to_ordereddict
    rclpy.init();node=Node('parking_calibration_readonly_recorder');events=[]
    raw=(root/'raw.jsonl').open('w');start=time.monotonic()
    def receive(topic,msg):
        data=message_to_ordereddict(msg)
        if TOPICS[topic]=='std_msgs/msg/String':
            try:data=json.loads(msg.data)
            except (json.JSONDecodeError,TypeError):data=dict(raw_string=msg.data,decode_error=True)
        event=dict(topic=topic,receipt_monotonic_ns=time.monotonic_ns(),receipt_ros_ns=node.get_clock().now().nanoseconds,data=data)
        raw.write(json.dumps(event,allow_nan=False)+'\n');raw.flush();events.append(event)
    subscriptions=[]
    try:
        for topic,kind in TOPICS.items():
            subscriptions.append(node.create_subscription(get_message(kind),topic,lambda msg,t=topic:receive(t,msg),
                QoSProfile(depth=256,reliability=ReliabilityPolicy.BEST_EFFORT)))
        dump(root/'session.json',dict(ros_domain_id=os.environ.get('ROS_DOMAIN_ID','0'),topics=TOPICS,seconds=seconds,
            command_transmission=False,time_basis='ROS host receipt and monotonic; native source odometry also retained'))
        while rclpy.ok() and time.monotonic()-start<seconds:rclpy.spin_once(node,timeout_sec=.05)
    finally:
        raw.close();node.destroy_node();rclpy.shutdown()
        result=summary(events);result['elapsed_wall_s']=time.monotonic()-start;dump(root/'summary.json',result)
        print(json.dumps(result,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('record');c.add_argument('--output',required=True);c.add_argument('--seconds',type=float,default=30.)
    s=sub.add_parser('inspect');s.add_argument('record')
    a=p.parse_args()
    if a.command=='record':capture(a.output,a.seconds)
    else:print(json.dumps(summary(json.loads(l) for l in Path(a.record).open()),indent=2))


if __name__=='__main__':main()
