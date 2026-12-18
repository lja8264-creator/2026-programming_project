"""MORAI JPEG fragments display raw video and visibly signal lost input."""
import socket,struct,time
import cv2,numpy as np,rclpy
from morai_camera.camera_receiver import CameraReceiverNode


def test_raw_frame_window_and_stream_loss_are_distinct(monkeypatch):
    shown=[]
    for name in ['namedWindow','resizeWindow','destroyWindow']:
        monkeypatch.setattr(cv2,name,lambda *args:None)
    monkeypatch.setattr(cv2,'imshow',lambda name,frame:shown.append(frame.copy()))
    monkeypatch.setattr(cv2,'waitKey',lambda delay:0)
    monkeypatch.setattr(cv2,'getWindowProperty',lambda *args:1.)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
        probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    assert port not in (9092,9093,9094)
    rclpy.init(args=['--ros-args','-p',f'camera_port:={port}','-p','show_window:=true'])
    node=CameraReceiverNode()
    try:
        node.update_window();assert shown[-1].shape==(540,960,3)
        ok,jpeg=cv2.imencode('.jpg',np.full((24,32,3),128,np.uint8));assert ok
        packet=b'MOR'+struct.pack('<QII',1,0,len(jpeg))+jpeg.tobytes()+b'EI'
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sender:
            sender.sendto(packet,('127.0.0.1',port));node.receive()
        assert node.count==1 and node.packets==1
        node.update_window();assert shown[-1].shape==(24,32,3)
        assert np.all(shown[-1]==128)
        assert node.count_publishers('/vehicle/control_cmd')==0
        node.last_frame=time.monotonic()-1.;node.update_window()
        assert shown[-1].shape==(540,960,3)
    finally:
        node.destroy_node();rclpy.shutdown()


def test_skipped_decode_keeps_fragment_assembly_ready_for_next_frame(monkeypatch):
    from morai_camera.lane_core import CameraReceiver
    reader=CameraReceiver();calls=[]
    monkeypatch.setattr(cv2,'imdecode',lambda *args:calls.append(True) or np.zeros((2,2,3),np.uint8))
    jpeg=b'\xff\xd8test'
    def packet(frame,index,data,end):
        return b'MOR'+struct.pack('<QII',frame,index,len(data))+data+end
    assert reader.feed(packet(1,0,jpeg[:3],b'AI'),decode=False) is None
    assert reader.feed(packet(1,1,jpeg[3:],b'EI'),decode=False) is None
    assert not calls and not reader.parts
    assert reader.feed(packet(2,0,jpeg,b'EI')) is not None
    assert calls==[True]
