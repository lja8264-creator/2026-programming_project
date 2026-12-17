"""MORAI camera UDP fragments -> standard ROS Image; no vehicle UDP socket."""
import json
import socket
import time

import cv2
import numpy as np

from cv_bridge import CvBridge
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .lane_core import CameraReceiver


class CameraReceiverNode(Node):
    def __init__(self):
        super().__init__('camera_receiver')
        params={'bind_ip':'0.0.0.0','camera_port':9092,'frame_id':'camera_link','show_window':False}
        cfg={k:self.declare_parameter(k,v,ParameterDescriptor(read_only=True)).value for k,v in params.items()}
        if not 1<=cfg['camera_port']<=65535:raise ValueError('Invalid camera port')
        self.frame=cfg['frame_id'];self.camera_port=cfg['camera_port'];self.reader=CameraReceiver();self.bridge=CvBridge()
        self.last_frame=None;self.last_frame_id=None;self.count=0
        self.show_window=cfg['show_window'];self.display_frame=None;self.displayed_count=-1;self.packets=0
        self.window='MORAI Camera - OpenCV'
        self.publisher=self.create_publisher(Image,'/camera/image_raw',qos_profile_sensor_data)
        self.status_pub=self.create_publisher(String,'/camera/status',10)
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,4*1024*1024)
        try:self.sock.bind((cfg['bind_ip'],cfg['camera_port']))
        except OSError:
            self.sock.close();raise
        self.sock.setblocking(False)
        self.create_timer(.01,self.receive);self.create_timer(.5,self.status)
        if self.show_window:
            cv2.namedWindow(self.window,cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.window,960,540)
            self.create_timer(.04,self.update_window)
        self.get_logger().info(f"Camera UDP {cfg['bind_ip']}:{cfg['camera_port']} -> /camera/image_raw")

    def receive(self):
        latest=None
        for _ in range(1000):
            try:packet,_=self.sock.recvfrom(65535)
            except BlockingIOError:break
            self.packets+=1
            frame=self.reader.feed(packet)
            if frame is not None and self.reader.frame_id!=self.last_frame_id:
                latest=frame;self.last_frame_id=self.reader.frame_id
        if latest is None:return
        self.last_frame=time.monotonic();self.count+=1
        if self.show_window:self.display_frame=latest
        msg=self.bridge.cv2_to_imgmsg(latest,encoding='bgr8')
        msg.header.stamp=self.get_clock().now().to_msg();msg.header.frame_id=self.frame
        self.publisher.publish(msg)

    def status(self):
        age=None if self.last_frame is None else time.monotonic()-self.last_frame
        state='WAITING' if age is None else ('RECEIVING' if age<=.3 else 'STALE')
        self.status_pub.publish(String(data=json.dumps({'status':state,'frames':self.count,'packets':self.packets,'age_seconds':age})))

    def update_window(self):
        stale=self.last_frame is None or time.monotonic()-self.last_frame>.5
        if stale:
            canvas=np.zeros((540,960,3),dtype=np.uint8)
            text='WAITING FOR MORAI CAMERA UDP' if self.last_frame is None else 'CAMERA STREAM LOST'
            cv2.putText(canvas,text,(45,240),cv2.FONT_HERSHEY_SIMPLEX,.85,(0,210,255),2)
            cv2.putText(canvas,f'Camera destination: this PC / UDP {self.camera_port}',(45,290),cv2.FONT_HERSHEY_SIMPLEX,.65,(220,220,220),1)
            cv2.imshow(self.window,canvas)
        elif self.displayed_count!=self.count:
            cv2.imshow(self.window,self.display_frame);self.displayed_count=self.count
        if cv2.waitKey(1)&0xff in (ord('q'),27) or cv2.getWindowProperty(self.window,cv2.WND_PROP_VISIBLE)<1:
            self.context.try_shutdown()

    def destroy_node(self):
        self.sock.close()
        if self.show_window:cv2.destroyWindow(self.window)
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args);node=None
    try:
        node=CameraReceiverNode();rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
