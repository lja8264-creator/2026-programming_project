"""Actual Camera-5 JPEG stream, direct or timestamp-preserving labeler tap."""
import json,socket,struct,time
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge
from morai_camera.lane_core import CameraReceiver
from camera5_share import MAGIC,timestamp


class Camera5Receiver(Node):
    def __init__(self):
        super().__init__('camera5_lane_receiver')
        self.port=self.declare_parameter('camera_port',9202).value
        self.shared=self.declare_parameter('shared_tap',False).value
        if not 1024<=self.port<=65535 or self.port in (9093,9094):raise ValueError('Invalid Camera-5 receive port')
        self.reader=CameraReceiver();self.bridge=CvBridge();self.current_id=None;self.frame_stamp=0.
        self.last_id=None;self.last_rx=None;self.frames=0
        self.publisher=self.create_publisher(Image,'/camera5/image_raw',qos_profile_sensor_data)
        self.status_pub=self.create_publisher(String,'/camera5/status',10)
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,4*1024*1024)
        self.sock.setsockopt(socket.SOL_SOCKET,getattr(socket,'SO_TIMESTAMPNS',35),1)
        self.sock.bind(('127.0.0.1'if self.shared else '0.0.0.0',self.port));self.sock.setblocking(False)
        self.create_timer(.01,self.receive);self.create_timer(.5,self.status)

    def receive(self):
        latest=None;stamp=0.
        for _ in range(1000):
            try:data,anc,flags,address=self.sock.recvmsg(65535,socket.CMSG_SPACE(16))
            except BlockingIOError:break
            arrived=timestamp(anc)
            if self.shared:
                if len(data)<12 or data[:4]!=MAGIC:continue
                arrived=struct.unpack_from('<d',data,4)[0];data=data[12:]
            if len(data)<21 or data[:3]!=b'MOR':continue
            if data[3:11]!=self.current_id:self.current_id=data[3:11];self.frame_stamp=arrived
            frame=self.reader.feed(data)
            if frame is not None and self.reader.frame_id!=self.last_id:
                self.last_id=self.reader.frame_id;latest=frame;stamp=self.frame_stamp
        if latest is None or not 0<=time.time()-stamp<=.5:return
        msg=self.bridge.cv2_to_imgmsg(latest,encoding='bgr8');msg.header.frame_id='Camera-5'
        ns=int(stamp*1e9);msg.header.stamp.sec=ns//1000000000;msg.header.stamp.nanosec=ns%1000000000
        self.publisher.publish(msg);self.frames+=1;self.last_rx=time.monotonic()

    def status(self):
        self.status_pub.publish(String(data=json.dumps(dict(camera_id=5,source_port=9202,receive_port=self.port,
            shared_tap=self.shared,frames=self.frames,age_seconds=None if self.last_rx is None else time.monotonic()-self.last_rx))))

    def destroy_node(self):self.sock.close();return super().destroy_node()


def main():
    rclpy.init();node=None
    try:node=Camera5Receiver();rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
