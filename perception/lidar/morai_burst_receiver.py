"""MORAI-only complete-frame UDP receiver; emits packets, never vehicle commands."""
from array import array
import json
import socket
import struct
import sys
import time
from threading import Event,Lock,Thread

import rclpy
from morai_common.executor import spin as morai_spin
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import String
from velodyne_msgs.msg import VelodynePacket,VelodyneScan

from .morai_burst import BurstAssembler,kernel_metadata


class MoraiBurstReceiver(Node):
    def __init__(self):
        super().__init__('morai_lidar_burst_receiver')
        def param(k,v):return self.declare_parameter(k,v,ParameterDescriptor(read_only=True)).value
        self.port=param('port',2368);self.device=param('device_ip','127.0.0.1')
        self.frame=param('frame_id','velodyne');requested=param('receive_buffer_bytes',4194304)
        self.maximum_age=param('stale_timeout',.5)
        if sys.platform!='linux' or struct.calcsize('l')!=8:raise ValueError('Linux 64-bit kernel timestamps required')
        if not 1<=self.port<=65535 or requested<212992 or not self.frame or self.maximum_age!=.5:
            raise ValueError('Invalid MORAI input parameters; keep the 0.5s source age guard')
        if self.get_parameter('use_sim_time').value:raise ValueError('Kernel host timestamps require host ROS time')
        self.assembler=BurstAssembler();self.lock=Lock();self.latest=None;self.stop=Event()
        self.error=None;self.packets=0;self.kernel_drops=0;self.superseded=0;self.published=0;self.expired=0
        self.metadata_errors=0;self.last_packet=None;self.last_scan=None;self.last_source_ns=None
        self.publisher=self.create_publisher(VelodyneScan,'/velodyne_packets',QoSProfile(depth=1))
        self.diagnostics=self.create_publisher(String,'/lidar/transport_status',10)
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        try:
            self.sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,requested)
            # Python does not expose these constants on Ubuntu's build. Values
            # are the Linux x86-64 UAPI SO_TIMESTAMPNS and SO_RXQ_OVFL.
            self.sock.setsockopt(socket.SOL_SOCKET,35,1)
            self.sock.setsockopt(socket.SOL_SOCKET,40,1)
            self.sock.bind(('0.0.0.0',self.port));self.sock.settimeout(.1)
        except Exception:self.sock.close();raise
        self.actual_buffer=self.sock.getsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF)
        self.create_timer(.005,self.publish_latest);self.create_timer(.5,self.status)
        self.worker=Thread(target=self.receive,name='morai-lidar-udp',daemon=True);self.worker.start()
        self.get_logger().info(f'MORAI 75-packet frames, kernel timestamps, UDP {self.port}, receive buffer {self.actual_buffer} bytes')

    def receive(self):
        try:
            while not self.stop.is_set():
                try:data,ancillary,flags,address=self.sock.recvmsg(2048,socket.CMSG_SPACE(16)+socket.CMSG_SPACE(4))
                except socket.timeout:continue
                if self.device and address[0]!=self.device:continue
                self.packets+=1;self.last_packet=time.monotonic()
                if flags&(socket.MSG_TRUNC|socket.MSG_CTRUNC):
                    self.metadata_errors+=1;self.assembler.reset();continue
                try:stamp,drops=kernel_metadata(ancillary)
                except ValueError:
                    self.metadata_errors+=1;self.assembler.reset();continue
                if drops is not None:self.kernel_drops=drops
                scan=self.assembler.feed(data,stamp)
                if scan is not None:
                    with self.lock:
                        if self.latest is not None:self.superseded+=1
                        self.latest=scan
        except Exception as error:
            if not self.stop.is_set():self.error=str(error);self.get_logger().error('UDP worker failed: '+self.error)

    def publish_latest(self):
        with self.lock:scan,self.latest=self.latest,None
        if scan is None:return
        source_ns=scan.packets[-1][1]
        age=(self.get_clock().now().nanoseconds-source_ns)/1e9
        if not 0<=age<=self.maximum_age:self.expired+=1;return
        msg=VelodyneScan();msg.header.frame_id=self.frame
        msg.header.stamp.sec,msg.header.stamp.nanosec=divmod(source_ns,10**9)
        packets=[]
        for data,stamp in scan.packets:
            p=VelodynePacket();p.stamp.sec,p.stamp.nanosec=divmod(stamp,10**9)
            p.data=array('B',data);packets.append(p)
        msg.packets=packets;self.publisher.publish(msg)
        self.published+=1;self.last_scan=time.monotonic();self.last_source_ns=source_ns

    def status(self):
        delivery_age=None if self.last_scan is None else time.monotonic()-self.last_scan
        age=None if self.last_source_ns is None else (self.get_clock().now().nanoseconds-self.last_source_ns)/1e9
        state='ERROR' if self.error else 'WAITING' if age is None else 'RECEIVING' if 0<=age<=.5 else 'STALE'
        self.diagnostics.publish(String(data=json.dumps(dict(status=state,error=self.error,
            timestamp_basis='kernel_host_receipt',receive_buffer_bytes=self.actual_buffer,
            packets=self.packets,kernel_dropped_packets=self.kernel_drops,metadata_errors=self.metadata_errors,
            scans=self.published,superseded_scans=self.superseded,expired_scans=self.expired,
            scan_age_s=age,receive_age_s=delivery_age,source_stamp_ns=self.last_source_ns,
            packet_receive_age_s=None if self.last_packet is None else time.monotonic()-self.last_packet,
            assembly=dict(self.assembler.counts)))))

    def destroy_node(self):
        self.stop.set();self.worker.join(timeout=.5);self.sock.close()
        return super().destroy_node()


def main():
    rclpy.init();node=None
    try:node=MoraiBurstReceiver();morai_spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
