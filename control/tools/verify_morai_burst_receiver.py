#!/usr/bin/env python3
"""Private UDP/domain 118 integration: complete frames, native decoder and age.

Synthetic packets only. Never accesses live MORAI UDP or sends vehicle commands.
"""
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import time


def packet(index,tick):
    data=bytearray(1206)
    for block in range(12):
        struct.pack_into('<HH',data,block*100,0xeeff,index*480+block*40)
        data[block*100+4:block*100+100]=struct.pack('<HB',5000,80)*32
    struct.pack_into('<I',data,1200,tick);data[-2:]=bytes([0x37,0x22])
    return bytes(data)


def main():
    root=Path(__file__).resolve().parents[1];vendor=root/'vendor/velodyne/root/opt/ros/jazzy'
    lib=str(vendor/'lib');py=str(vendor/'lib/python3.12/site-packages')
    if lib not in os.environ.get('LD_LIBRARY_PATH','').split(':'):
        env=dict(os.environ);env['LD_LIBRARY_PATH']=lib+':'+env.get('LD_LIBRARY_PATH','')
        env['PYTHONPATH']=py+':'+env.get('PYTHONPATH','')
        os.execve(sys.executable,[sys.executable,*sys.argv],env)
    sys.path.insert(0,py)
    os.environ['ROS_DOMAIN_ID']='118';os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE']='LOCALHOST'
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from sensor_msgs.msg import PointCloud2
    from sensor_msgs_py import point_cloud2
    from std_msgs.msg import String
    from velodyne_msgs.msg import VelodyneScan
    from morai_lidar_perception.morai_burst_receiver import MoraiBurstReceiver
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM)as probe:
        probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    rclpy.init(args=['--ros-args','-p',f'port:={port}'])
    receiver=MoraiBurstReceiver();probe=rclpy.create_node('isolated_morai_receiver_probe')
    executor=SingleThreadedExecutor();executor.add_node(receiver);executor.add_node(probe)
    scans=[];clouds=[];transport=[]
    probe.create_subscription(VelodyneScan,'/velodyne_packets',scans.append,10)
    probe.create_subscription(PointCloud2,'/velodyne_points',clouds.append,10)
    probe.create_subscription(String,'/lidar/transport_status',lambda m:transport.append(json.loads(m.data)),10)
    def spin(seconds):
        end=time.monotonic()+seconds
        while time.monotonic()<end:executor.spin_once(timeout_sec=.005)
    sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    def send(tick,missing=None):
        before=time.time_ns()
        for i in range(75):
            if i!=missing:sender.sendto(packet(i,tick),('127.0.0.1',port))
        return before,time.time_ns()
    def tick(scan):return struct.unpack_from('<I',bytes(scan.packets[0].data),1200)[0]
    command=[str(vendor/'lib/velodyne_pointcloud/velodyne_transform_node'),'--ros-args',
             '-p',f'calibration:={vendor}/share/velodyne_pointcloud/params/VLP16db.yaml',
             '-p','model:=VLP16','-p','organize_cloud:=true','-p',"fixed_frame:=''",'-p',"target_frame:=''"]
    report=dict(synthetic=True,domain=118,vehicle_commands=False)
    process=None
    try:
        with tempfile.TemporaryFile()as log:
            process=subprocess.Popen(command,env=dict(os.environ),stdout=log,stderr=log)
            spin(1.5)
            if process.poll() is not None:
                log.seek(0);raise RuntimeError(log.read().decode(errors='replace')[-3000:])
            for i in range(4):send(i);spin(.15)
            assert [tick(s)for s in scans]==list(range(4))
            assert len(clouds)==4 and all(m.width*m.height==28800 for m in clouds)
            assert [m.header.stamp for m in clouds]==[m.header.stamp for m in scans]
            assert all(bytes(p.data)==packet(i,tick(s))for s in scans for i,p in enumerate(s.packets))
            send(4,missing=37);spin(.15)
            assert len(scans)==4
            send(5);spin(.15);assert len(scans)==5 and tick(scans[-1])==5
            # Let UDP run while the ROS executor is paused. Header must retain
            # the kernel arrival time, not become fresh when publishing resumes.
            before,after=send(6);time.sleep(.12);spin(.1)
            stamp=scans[-1].header.stamp.sec*10**9+scans[-1].header.stamp.nanosec
            assert tick(scans[-1])==6 and before<=stamp<=after
            assert time.time_ns()-stamp>=120_000_000
            send(7);time.sleep(.02);send(8);time.sleep(.02);spin(.1)
            assert tick(scans[-1])==8 and 7 not in [tick(s)for s in scans]
            old_count=len(scans);send(9);time.sleep(.55);spin(.1)
            assert len(scans)==old_count and receiver.expired>=1
            assert transport[-1]['status']=='STALE' and transport[-1]['scan_age_s']>.5
            send(10);spin(.15);assert tick(scans[-1])==10
            assert receiver.metadata_errors==0 and receiver.kernel_drops==0
            time_arrays=[point_cloud2.read_points(c,field_names=('time',),skip_nans=False)['time'] for c in clouds]
            report.update(passed=True,complete_scan_count=len(scans),native_cloud_count=len(clouds),
                malformed_frame_rejected=True,delayed_publish_preserved_kernel_time=True,
                expired_frame_rejected=True,latest_complete_only=True,diagnostics_use_original_source_age=True,
                receive_buffer_bytes=receiver.actual_buffer,kernel_dropped_packets=receiver.kernel_drops,
                metadata_errors=receiver.metadata_errors,assembly=dict(receiver.assembler.counts),
                maximum_cloud_point_time_span_s=max(float(t.max()-t.min())for t in time_arrays))
    finally:
        sender.close()
        if process is not None:
            process.terminate()
            try:process.wait(timeout=3.)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        executor.shutdown();receiver.destroy_node();probe.destroy_node();rclpy.shutdown()
    output=root/'verification/morai_burst_receiver_integration.json'
    output.parent.mkdir(exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
