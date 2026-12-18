#!/usr/bin/env python3
"""Isolated-domain real-model image inference. No live camera/vehicle ports."""
import argparse,json,os,signal,subprocess,time
from pathlib import Path


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--image',required=True);args=ap.parse_args()
    os.environ['ROS_DOMAIN_ID']='191';os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE']='LOCALHOST'
    os.environ.pop('ROS_STATIC_PEERS',None)
    import cv2,rclpy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image
    from std_msgs.msg import String
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    root=Path(__file__).resolve().parents[1]
    frame=cv2.imread(args.image)
    if frame is None:raise ValueError('A readable positive traffic-light test image is required')
    log=(root/'verification/traffic_node_isolated_processes_20261102.log').open('w')
    command=['ros2','launch','morai_traffic_light','traffic_lights.launch.py',
        'start_camera:=false','show_window:=false',f'weights:={root}/models/traffic_6class/best.pt',
        f'inference_python:={root}/.venv-traffic/bin/python']
    proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    rclpy.init();node=rclpy.create_node('traffic_node_isolated_fixture');data={};stamps=set();received=[]
    qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
    pub=node.create_publisher(Image,'/camera/image_raw',qos);bridge=CvBridge()
    node.create_subscription(String,'/camera/traffic_status',lambda m:data.update(status=json.loads(m.data)),10)
    def detected(msg):
        value=json.loads(msg.data);data['result']=value
        received.append(value)
    node.create_subscription(String,'/camera/traffic_detections',detected,10)
    node.create_subscription(Image,'/camera/traffic_overlay',lambda m:data.update(overlay_stamp=m.header.stamp.sec*10**9+m.header.stamp.nanosec),qos)
    try:
        end=time.monotonic()+20;next_image=0.
        while time.monotonic()<end:
            if proc.poll()is not None:raise RuntimeError('Detector exited; inspect isolated process log')
            if time.monotonic()>=next_image:
                msg=bridge.cv2_to_imgmsg(frame,'bgr8');msg.header.frame_id='test_camera_link';msg.header.stamp=node.get_clock().now().to_msg()
                stamps.add(msg.header.stamp.sec*10**9+msg.header.stamp.nanosec);pub.publish(msg);next_image=time.monotonic()+.1
            rclpy.spin_once(node,timeout_sec=.02)
            if len(received)>=3 and data.get('overlay_stamp')in stamps and data.get('result',{}).get('detections'):break
        assert len(received)>=3 and data.get('result',{}).get('detections'),'No positive inference'
        assert all(v['frame_id']=='test_camera_link' and v['stamp']['sec']*10**9+v['stamp']['nanosec']in stamps for v in received)
        end=time.monotonic()+1.5
        while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.05)
        assert data['status']['status']=='STALE','Missing image stream must become stale'
        marker=len(received);end=time.monotonic()+.3
        while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.05)
        assert len(received)==marker,'Stale image generated more detections'
        result=dict(passed=True,isolated_ros_domain=191,synthetic_image_source_only=True,
            positive_inference_frames=len(received),source_stamps_preserved=True,
            final_status=data['status']['status'],detections=data['result']['detections'])
        (root/'verification/traffic_node_isolated_result_20261102.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    finally:
        node.destroy_node();rclpy.shutdown()
        if proc.poll()is None:
            proc.send_signal(signal.SIGINT)
            try:proc.wait(timeout=12)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5)
        log.close()

if __name__=='__main__':main()
