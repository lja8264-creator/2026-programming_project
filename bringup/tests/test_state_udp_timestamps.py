"""Real private UDP: queueing cannot erase pose history or freshen old data."""
import socket
import select
import struct
import time
from types import SimpleNamespace

import pytest
import rclpy
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from morai_vehicle_interface.vehicle_state_publisher import VehicleStatePublisher
from morai_common.udp_timing import kernel_metadata


def packet(sequence,x=0.):
    data=bytearray(181);data[:11]=b'#MoraiInfo$';data[-2:]=b'\r\n'
    struct.pack_into('<I',data,11,152);struct.pack_into('<Q',data,27,sequence)
    struct.pack_into('<f',data,37,0.);struct.pack_into('<i',data,41,1)
    struct.pack_into('<6f',data,77,x,0.,0.,0.,0.,0.)
    return bytes(data)


@pytest.fixture
def receiver():
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM)as probe:
        probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    rclpy.init(args=['--ros-args','-p',f'status_port:={port}','-p','stale_timeout:=0.05'])
    node=VehicleStatePublisher();sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    odom=[];states=[]
    node.publisher=SimpleNamespace(publish=odom.append)
    node.state_publisher=SimpleNamespace(publish=states.append)
    # Establish ingress timestamping on this newly created private socket
    # before the queued-packet experiment. Require the warm-up stamp to be
    # inside sendto's interval; the delayed-drain assertions stay strict.
    try:
        until=time.monotonic()+.2
        while True:
            before=time.time_ns();sender.sendto(b'timestamp-warmup',('127.0.0.1',port));after=time.time_ns()
            assert select.select([node.sock],[],[],.1)[0],'Private UDP warm-up was not received'
            _,ancillary,_,_=node.sock.recvmsg(4096,socket.CMSG_SPACE(16)+socket.CMSG_SPACE(4))
            stamp,_=kernel_metadata(ancillary)
            if before<=stamp<=after:break
            if time.monotonic()>until:raise AssertionError('Kernel ingress timestamping did not become ready')
            time.sleep(.001)
        yield node,sender,port,odom,states
    finally:sender.close();node.destroy_node();rclpy.shutdown()


def ns(stamp):return stamp.sec*10**9+stamp.nanosec


def test_delayed_drain_preserves_all_real_poses_and_only_newest_control(receiver):
    node,sender,port,odom,states=receiver
    before=time.time_ns();sender.sendto(packet(1,1.),('127.0.0.1',port))
    time.sleep(.03)
    sender.sendto(packet(2,2.),('127.0.0.1',port));after=time.time_ns()
    node.receive()
    assert len(odom)==2 and len(states)==1
    assert [p.pose.pose.position.x for p in odom]==[1.,2.]
    assert before<=ns(odom[0].header.stamp)<ns(odom[1].header.stamp)<=after
    assert ns(odom[1].header.stamp)-ns(odom[0].header.stamp)>=20_000_000
    assert states[0].header==odom[-1].header and states[0].pose.position.x==2.


def test_old_queued_packet_cannot_become_a_fresh_vehicle_state(receiver):
    node,sender,port,odom,states=receiver
    sender.sendto(packet(1),('127.0.0.1',port));sent=time.time_ns();time.sleep(.07)
    node.receive()
    assert len(odom)==1 and ns(odom[0].header.stamp)<=sent
    assert states[-1].status==CmdAndPoseVel.STALE
    assert time.monotonic()-node.last_rx>=.05
    node.publish_diagnostics()
    assert states[-1].status==CmdAndPoseVel.STALE and states[-1].header==odom[0].header


def test_duplicate_frame_does_not_refresh_original_kernel_receipt(receiver):
    node,sender,port,odom,states=receiver
    sender.sendto(packet(1),('127.0.0.1',port));node.receive();original=node.last_rx
    time.sleep(.01);sender.sendto(packet(1),('127.0.0.1',port));node.receive()
    assert len(odom)==1 and len(states)==1 and node.last_rx==original
    assert node.duplicate_packets==1 and node.metadata_errors==0
