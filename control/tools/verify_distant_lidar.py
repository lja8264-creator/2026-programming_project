#!/usr/bin/env python3
"""Run the installed detector with synthetic PointCloud2 in domain105; no UDP."""
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

os.environ['ROS_DOMAIN_ID']='105'
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import StaticTransformBroadcaster
from vehicle_state_interface_msgs.msg import LidarObstacles
from visualization_msgs.msg import Marker, MarkerArray

WS=Path(__file__).resolve().parents[1]


def main():
    rclpy.init(args=[]);node=rclpy.create_node('distant_detection_probe')
    log=tempfile.TemporaryFile(mode='w+')
    proc=subprocess.Popen(['ros2','launch','morai_lidar_perception','lidar.launch.py',
                           'start_driver:=false','publish_sensor_tf:=false','rviz:=false','deskew_enabled:=false',
                           'input_topic:=/test/lidar_points'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    publisher=node.create_publisher(PointCloud2,'/test/lidar_points',qos_profile_sensor_data)
    seen={}
    subs=[node.create_subscription(LidarObstacles,'/perception/lidar_obstacles',lambda m:seen.update(objects=m),10),
          node.create_subscription(MarkerArray,'/lidar/obstacle_markers',lambda m:seen.update(markers=m),
                                   QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))]
    rng=np.random.default_rng(1)
    x,y=np.meshgrid(np.linspace(4.,30.,75),np.linspace(-8.,8.,50))
    ground=np.column_stack([x.ravel(),y.ravel(),rng.normal(0,.005,x.size)])
    boxes=[rng.uniform((cx-.5,cy-.5,.25),(cx+.5,cy+.5,1.5),(500,3)) for cx,cy in ((10.,0.),(18.,5.))]
    points=np.vstack([ground,*boxes]).astype(np.float32)
    def spin(seconds,frame=None,stale=False,sensor=False):
        end=time.monotonic()+seconds;last_send=0.
        while time.monotonic()<end:
            assert proc.poll() is None,'Detector launch exited'
            if frame is not None and time.monotonic()-last_send>.1:
                h=Header();h.frame_id=frame;h.stamp=node.get_clock().now().to_msg()
                if stale:h.stamp.sec-=2
                data=points-np.array([.2,-.1,1.5],np.float32) if sensor else points
                publisher.publish(point_cloud2.create_cloud_xyz32(h,data));last_send=time.monotonic()
            rclpy.spin_once(node,timeout_sec=.01)
    def wait(pred,**kwargs):
        end=time.monotonic()+8
        while time.monotonic()<end and not pred():spin(.15,**kwargs)
        assert pred(),str({k:getattr(v,'status','markers') for k,v in seen.items()})
    result={}
    try:
        wait(lambda:'objects' in seen and seen['objects'].status=='WAITING_FOR_LIDAR')
        wait(lambda:publisher.get_subscription_count()>0)
        wait(lambda:'objects' in seen and seen['objects'].valid,frame='base_link')
        objects=seen['objects'];assert len(objects.objects)==2
        assert abs(objects.objects[0].center.x-10.)<.15
        assert abs(objects.objects[0].distance_m-9.5)<.15
        wait(lambda:'markers' in seen and len(seen['markers'].markers)==5,frame='base_link')
        wait(lambda:seen['objects'].status=='STALE_LIDAR')
        assert not seen['objects'].valid and not seen['objects'].objects
        wait(lambda:len(seen['markers'].markers)==1)
        assert seen['markers'].markers[0].action==Marker.DELETEALL
        wait(lambda:seen['objects'].status.startswith('TF_UNAVAILABLE'),frame='test_velodyne',sensor=True)
        broadcaster=StaticTransformBroadcaster(node)
        t=TransformStamped();t.header.frame_id='base_link';t.child_frame_id='test_velodyne'
        t.header.stamp=node.get_clock().now().to_msg();t.transform.translation.x=.2;t.transform.translation.y=-.1;t.transform.translation.z=1.5;t.transform.rotation.w=1.
        broadcaster.sendTransform(t)
        wait(lambda:seen['objects'].valid,frame='test_velodyne',sensor=True)
        assert abs(seen['objects'].objects[0].center.x-10.)<.15
        assert abs(seen['objects'].objects[0].center.y)<.15
        x,y=np.meshgrid(np.linspace(4.,49.,115),np.linspace(-8.,8.,50))
        far_ground=np.column_stack([x.ravel(),y.ravel(),np.zeros(x.size)])
        sparse=np.array([[45.+dx,0.,z] for dx in (-.35,.35) for z in (.4,1.4)])
        points=np.vstack([far_ground,sparse]).astype(np.float32)
        wait(lambda:seen['objects'].valid and len(seen['objects'].objects)==1
             and seen['objects'].objects[0].center.x>44.,frame='base_link')
        assert seen['objects'].objects[0].point_count==4
        sparse=np.array([[45.,0.,1.],[45.3,0.,1.],[45.6,0.,1.]])
        points=np.vstack([far_ground,sparse]).astype(np.float32)
        wait(lambda:seen['objects'].valid and len(seen['objects'].objects)==1
             and seen['objects'].objects[0].center.x>44.
             and seen['objects'].objects[0].point_count==3,frame='base_link')
        wait(lambda:seen['objects'].status=='STALE_LIDAR',frame='base_link',stale=True)
        result={'synthetic_only':True,'domain':105,'sparse_45m_object_detected':True,'three_point_45m_single_ring_detected':True,'objects_detected':2,'rviz_boxes_and_labels':4,
                'stale_scan_invalidates_and_clears':True,'missing_tf_invalidates':True,
                'correct_tf_recovers':True,'old_timestamp_rejected':True,'vehicle_commands_sent':False}
    finally:
        proc.send_signal(signal.SIGINT)
        try:proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=3)
        node.destroy_node();rclpy.shutdown();log.seek(0);output=log.read();log.close()
        (WS/'verification').mkdir(exist_ok=True);(WS/'verification/distant_lidar_test.log').write_text(output)
        if not result:print(output[-12000:])
        assert proc.returncode==0,'Shutdown failed'
        assert 'Traceback' not in output,output[-12000:]
    (WS/'verification/distant_lidar_test.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
