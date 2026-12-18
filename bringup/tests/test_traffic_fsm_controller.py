"""Traffic ceilings override fixed cruise without revoking manual stop authority."""
import json
import pytest
import rclpy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from test_lattice_controller import setup_node,local

class Capture:
    def publish(self,msg):self.msg=msg

@pytest.fixture
def controller():
    n,route=setup_node(speed=50.,fixed=True)
    n.publisher=Capture();n.traffic_enabled=True
    plan=local(n,route);plan.target_speed_mps=50/3.6;n.on_local(plan)
    yield n
    n.destroy_node();rclpy.shutdown()


def constraint(n,cap,state='STOPPED_RED'):
    now=n.get_clock().now().nanoseconds/1e9
    return dict(stamp=now,state_stamp=now,route_stamp=[n.route.header.stamp.sec,n.route.header.stamp.nanosec],
        map_id=n.route.map_id,frame_id=n.frame,input_valid=True,stop=cap==0.,speed_limit_mps=cap,state=state)


def test_red_zero_overrides_fixed_cruise_and_green_resumes_same_armed_mission(controller):
    n=controller;n.on_traffic_constraint(String(data=json.dumps(constraint(n,0.))))
    n.tick();assert n.active and n.started and n.publisher.msg.active
    assert n.publisher.msg.stop and n.publisher.msg.target_speed_mps==0.
    n.on_traffic_constraint(String(data=json.dumps(constraint(n,50/3.6,'PROCEED'))))
    n.tick();assert n.active and not n.publisher.msg.stop and n.publisher.msg.target_speed_mps>0.


def test_positive_traffic_cap_is_final_after_fixed_speed_policies(controller):
    n=controller;n.on_traffic_constraint(String(data=json.dumps(constraint(n,1.2,'APPROACH_RED'))))
    n.command_speed=50.;n.tick()
    assert 0.<n.publisher.msg.target_speed_mps<=1.2


def test_missing_or_wrong_route_constraint_cannot_move(controller):
    n=controller;n.tick();assert n.active and n.publisher.msg.stop
    value=constraint(n,50/3.6,'PROCEED');value['route_stamp']=[0,0]
    n.on_traffic_constraint(String(data=json.dumps(value)));n.tick()
    assert n.publisher.msg.stop and n.publisher.msg.target_speed_mps==0.


def test_green_cannot_resume_after_explicit_manual_stop(controller):
    n=controller;n.on_traffic_constraint(String(data=json.dumps(constraint(n,0.))));n.tick()
    n.stop(Trigger.Request(),Trigger.Response())
    n.on_traffic_constraint(String(data=json.dumps(constraint(n,50/3.6,'PROCEED'))));n.tick()
    assert not n.active and not n.started and not n.publisher.msg.active


def test_green_allows_stationary_steering_alignment_to_finish(controller):
    import math,time
    from copy import deepcopy
    from geometry_msgs.msg import PoseStamped
    n=controller;n.curvature_lookahead=True
    plan=deepcopy(n.local);plan.poses=[]
    for i in range(101):
        a=i/100.;p=PoseStamped();p.pose.position.x=8.*math.sin(a);p.pose.position.y=8.*(1.-math.cos(a))
        p.pose.orientation.z=math.sin(a/2);p.pose.orientation.w=math.cos(a/2);plan.poses.append(p)
    n.on_local(plan);n.local_key=None
    n.on_traffic_constraint(String(data=json.dumps(constraint(n,50/3.6,'PROCEED'))))
    n.last=time.monotonic()-.05;n.tick()
    assert n.follower is not None and n.local_follower.reason=='ALIGN_STEERING'
    assert n.publisher.msg.target_speed_mps==0. and not n.publisher.msg.stop
    assert n.publisher.msg.steering_tire_angle>0.
    for _ in range(25):
        n.last=time.monotonic()-.05;n.tick()
    assert n.publisher.msg.target_speed_mps>0. and not n.publisher.msg.stop


def test_red_keeps_brake_authority_during_same_alignment(controller):
    n=controller;n.on_traffic_constraint(String(data=json.dumps(constraint(n,0.))))
    n.tick();assert n.publisher.msg.stop and n.publisher.msg.target_speed_mps==0.
