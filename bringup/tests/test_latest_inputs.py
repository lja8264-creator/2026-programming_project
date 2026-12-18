"""Fresh input ingestion must continue while one planning cycle is busy."""
import threading,time
import rclpy
from rclpy.executors import MultiThreadedExecutor
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from morai_navigation.latest_inputs import LatestInputs
from morai_navigation.lattice_route_planner import LatticeRoutePlanner


def test_coalescing_keeps_scan_pose_history_and_original_receive_times():
    box=LatestInputs(pose_history=3)
    box.put('raw','old',1.);box.put('pose','a',1.1);box.put('state','old',1.2)
    box.put('pose','b',1.3);box.put('raw','latest',1.4);box.put('pose','c',1.5)
    box.put('state','latest',1.6);box.put('pose','d',1.7)
    entries=box.take()
    assert [(key,msg,rx) for _,key,msg,rx in entries]==[
        ('pose','b',1.3),('raw','latest',1.4),('pose','c',1.5),('state','latest',1.6),('pose','d',1.7)]
    assert not box.take()


def test_ros_input_callback_is_not_blocked_by_busy_planning_group():
    rclpy.init();n=LatticeRoutePlanner();sender=rclpy.create_node('mailbox_test_sender')
    executor=MultiThreadedExecutor(num_threads=2);executor.add_node(n);executor.add_node(sender)
    entered=threading.Event();release=threading.Event()
    def slow_cycle():
        entered.set();release.wait(3.)
    timer=n.create_timer(.02,slow_cycle)
    pub=sender.create_publisher(CmdAndPoseVel,'/vehicle/state',1)
    thread=threading.Thread(target=executor.spin,daemon=True);thread.start()
    try:
        assert entered.wait(2.)
        msg=CmdAndPoseVel();msg.map_id=12345
        begin=time.monotonic();received=False
        while time.monotonic()-begin<2.:
            pub.publish(msg);time.sleep(.02)
            with n.input_mailbox.lock:
                sample=n.input_mailbox.latest.get('state')
                received=sample is not None and sample[2].map_id==12345
            if received:break
        assert received,'Input callback waited for route calculation to finish'
        assert n.state is None,'Input callback mutated the frozen planning snapshot'
        assert n.count_publishers('/vehicle/control_cmd')==0
    finally:
        release.set();n.destroy_timer(timer);executor.shutdown(timeout_sec=3.);thread.join(timeout=3.)
        n.destroy_node();sender.destroy_node();rclpy.shutdown()


def test_configured_scan_history_keeps_scan_needed_by_lagging_canonical_input():
    box=LatestInputs(pose_history=6,history_keys=('pose','raw'))
    box.put('raw','scan_a',1.)
    box.put('pose','pose_a',1.01)
    box.put('raw','scan_b',1.1)
    box.put('pose','pose_b',1.11)
    box.put('state','old_state',1.12)
    box.put('raw','scan_c',1.2)
    box.put('state','latest_state',1.21)
    rows=box.take()
    assert [(key,msg)for _,key,msg,_ in rows]==[
        ('raw','scan_a'),('pose','pose_a'),('raw','scan_b'),('pose','pose_b'),
        ('raw','scan_c'),('state','latest_state')]
