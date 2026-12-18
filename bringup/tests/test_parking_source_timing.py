"""Camera and pose source stamps survive CPU queueing without restamping."""
import struct
import time
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
import rclpy
from morai_camera.lane_core import CameraReceiver
from morai_common.udp_timing import sensor_timestamp_ns
from morai_vehicle_interface.vehicle_state_publisher import VehicleStatePublisher


def test_camera_fragment_timestamp_survives_decode_and_reordering():
    image=np.zeros((32,48,3),np.uint8);ok,jpeg=cv2.imencode('.jpg',image);assert ok
    raw=jpeg.tobytes();source=struct.pack('<II',1793870000,123000000)
    def part(index,data,last=False):
        return b'MOR'+source+struct.pack('<II',index,len(data))+data+(b'EI' if last else b'AI')
    reader=CameraReceiver();cut=len(raw)//2
    assert reader.feed(part(1,raw[cut:],True)) is None
    decoded=reader.feed(part(0,raw[:cut]))
    assert decoded.shape==image.shape
    assert reader.decoded_stamp_ns==1793870000123000000


@pytest.mark.parametrize('raw',[b'',b'1234567',struct.pack('<II',1,10**9),bytes(8)])
def test_invalid_sensor_clock_is_not_replaced_with_current_time(raw):
    with pytest.raises(ValueError):sensor_timestamp_ns(raw)


def test_vehicle_source_pose_has_native_stamp_and_preserves_existing_receipt_stamp():
    import socket
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    rclpy.init(args=['--ros-args','-p',f'status_port:={port}'])
    node=VehicleStatePublisher();legacy=[];source=[]
    node.publisher=SimpleNamespace(publish=legacy.append);node.source_publisher=SimpleNamespace(publish=source.append)
    try:
        native=time.time_ns()-20_000_000;sec,nsec=divmod(native,10**9)
        data=dict(timestamp=struct.pack('<II',sec,nsec),pose=[1.,2.,3.,0.,0.,0.],speed=0.,packet_length=181,parking_telemetry=None)
        receipt=native+10_000_000;node.publish_odometry(data,receipt)
        assert legacy[-1].header.stamp.sec*10**9+legacy[-1].header.stamp.nanosec==receipt
        assert source[-1].header.stamp.sec*10**9+source[-1].header.stamp.nanosec==native
        assert source[-1].pose==legacy[-1].pose
        data['timestamp']=struct.pack('<II',0,0);node.publish_odometry(data,receipt)
        assert len(source)==1 and len(legacy)==2
    finally:node.destroy_node();rclpy.shutdown()
