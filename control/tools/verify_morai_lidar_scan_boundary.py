#!/usr/bin/env python3
"""Isolated native Velodyne-driver check using synthetic MORAI packet bursts.

Only private loopback UDP and ROS domain 117 are used. No vehicle topics,
services, commands, live UDP sockets, or simulator configuration are touched.
"""
import argparse
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('verification/morai_lidar_scan_boundary.json'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    vendor = root / 'vendor/velodyne/root/opt/ros/jazzy'
    # Match the vendored message/library paths used by run_map_obstacles.sh.
    # Re-exec once because the dynamic linker reads its path at process start.
    python_path = str(vendor/'lib/python3.12/site-packages')
    library_path = str(vendor/'lib')
    if library_path not in os.environ.get('LD_LIBRARY_PATH','').split(':'):
        env=dict(os.environ)
        env['LD_LIBRARY_PATH']=library_path+':'+env.get('LD_LIBRARY_PATH','')
        env['PYTHONPATH']=python_path+':'+env.get('PYTHONPATH','')
        os.execve(sys.executable,[sys.executable,*sys.argv],env)
    sys.path.insert(0,python_path)
    os.environ['ROS_DOMAIN_ID'] = '117'
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from velodyne_msgs.msg import VelodyneScan

    rclpy.init(args=[])
    node = rclpy.create_node('isolated_morai_scan_boundary')
    rows = []
    def receive(msg):
        packets = msg.packets
        stamps = [p.stamp.sec + p.stamp.nanosec / 1e9 for p in packets]
        ids = [struct.unpack_from('<I', bytes(p.data), 1200)[0] for p in packets]
        first = [struct.unpack_from('<H', bytes(p.data), 2)[0] for p in packets]
        last = struct.unpack_from('<H', bytes(packets[-1].data), 1102)[0]
        rows.append(dict(count=len(packets), span_s=max(stamps)-min(stamps),
                         frame_ids=sorted(set(ids)), azimuths=first, last_block=last))
    subscription = node.create_subscription(VelodyneScan, '/velodyne_packets', receive, qos_profile_sensor_data)
    report = dict(synthetic=True, domain=117, vehicle_commands=False, trials={})
    try:
        for name, angle in [('legacy', -1.), ('morai_boundary', math.radians(355.))]:
            rows.clear()
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.bind(('127.0.0.1', 0)); port = probe.getsockname()[1]
            command = [str(vendor/'lib/velodyne_driver/velodyne_driver_node'), '--ros-args',
                       '-p', 'device_ip:=127.0.0.1', '-p', f'port:={port}', '-p', 'model:=VLP16',
                       '-p', 'rpm:=600.0', '-p', 'gps_time:=false', '-p', f'cut_angle:={angle}']
            with tempfile.TemporaryFile() as log:
                process = subprocess.Popen(command, env=dict(os.environ), stdout=log, stderr=log)
                try:
                    ready = time.monotonic()+4.
                    while time.monotonic()<ready and node.count_publishers('/velodyne_packets') == 0:
                        rclpy.spin_once(node, timeout_sec=.02)
                    assert process.poll() is None and node.count_publishers('/velodyne_packets')>0
                    # Graph discovery can precede DDS endpoint association.
                    # Do not classify an unassociated startup sample as loss.
                    associated = time.monotonic()+.8
                    while time.monotonic()<associated:rclpy.spin_once(node,timeout_sec=.02)
                    errors = []
                    def send():
                        try:
                            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                                for frame in range(12):
                                    for index in range(75):
                                        packet = bytearray(1206)
                                        for block in range(12):
                                            struct.pack_into('<HH', packet, block*100, 0xeeff, index*480+block*40)
                                        struct.pack_into('<I', packet, 1200, frame)
                                        packet[1204:1206] = bytes([0x37,0x22])
                                        sender.sendto(packet, ('127.0.0.1',port))
                                    time.sleep(.12)
                        except Exception as error:errors.append(str(error))
                    thread=threading.Thread(target=send);thread.start()
                    end=time.monotonic()+2.3
                    while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.01)
                    thread.join();assert not errors,errors
                finally:
                    process.terminate()
                    try:process.wait(timeout=3.)
                    except subprocess.TimeoutExpired:process.kill();process.wait()
                report['trials'][name]=list(rows)
            # Let discovery remove the terminated driver before the next trial.
            end=time.monotonic()+1.
            while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.02)
        legacy=report['trials']['legacy'];fixed=report['trials']['morai_boundary']
        report['legacy_reproduced_mixed_frames']=bool(legacy and all(r['count']==76 and len(r['frame_ids'])>1 for r in legacy))
        report['fixed_complete_unmixed_frames']=bool(len(fixed)==12 and all(
            r['count']==75 and len(r['frame_ids'])==1 and r['azimuths']==list(range(0,36000,480))
            and r['last_block']==35960 and r['span_s']<.02 for r in fixed))
        report['passed']=report['legacy_reproduced_mixed_frames'] and report['fixed_complete_unmixed_frames']
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='trials'}))
        if not report['passed']:raise SystemExit(1)
    finally:
        node.destroy_subscription(subscription);node.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
