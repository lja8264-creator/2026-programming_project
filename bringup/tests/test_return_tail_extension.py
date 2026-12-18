"""A finite planner return keeps its look-ahead after it joins the route (20:02:27 slowdown)."""
import copy,json,math
import numpy as np
from geometry_msgs.msg import PoseStamped
from test_local_path_executor import executor


def _return(n,status='RETURN_GLOBAL_SMOOTH',end_offset=0.,length=20.):
    c=copy.deepcopy(n.candidate);c.poses=[]
    xs=np.arange(0.,length+1e-9,.25)
    ys=np.where(xs<10.,-.5*(1+np.cos(np.pi*xs/10.))/2.,0.)+end_offset*(xs>=10.)
    yaw=np.arctan2(np.gradient(ys),np.gradient(xs))
    for x,y,h in zip(xs,ys,yaw):
        p=PoseStamped();p.header=copy.deepcopy(c.header);p.pose.position.x=float(x);p.pose.position.y=float(y)
        p.pose.orientation.z=math.sin(h/2.);p.pose.orientation.w=math.cos(h/2.);c.poses.append(p)
    c.status=status;c.target_speed_mps=8.;c.header.stamp=n.get_clock().now().to_msg()
    n.on_candidate(c)


def _drive(n,enabled,**kw):
    n.return_tail_extension=enabled;n.last_validated=None;n.validated_candidate=None
    n.state.pose.position.x=12.;n.state.pose.position.y=0.;n.state.twist.linear.x=6.
    n.state.header.stamp=n.get_clock().now().to_msg();n.on_state(n.state)
    _return(n,**kw);n.tick()
    return n.output.msg,json.loads(n.status_pub.msg.data)


def test_joined_return_is_extended_along_route(executor):
    old,_=_drive(executor,False)
    new,status=_drive(executor,True)
    # Without the tail the 8 m left of a 20 m window is exhausted (the
    # recorded EXECUTION_PATH_WINDOW_EXHAUSTED stop); with it the car continues.
    assert not old.valid and old.status=='BLOCKED: EXECUTION_PATH_WINDOW_EXHAUSTED'
    assert new.valid and new.target_speed_mps>0.,status
    assert status['return_tail_extension']['validation']=='VALID'
    assert max(p.pose.position.x for p in new.poses)>=31.
    assert all(abs(p.pose.position.y)<1e-6 for p in new.poses if p.pose.position.x>10.)


def test_return_not_on_route_is_not_extended(executor):
    new,status=_drive(executor,True,end_offset=.4)
    assert 'return_tail_extension' not in status
    assert max(p.pose.position.x for p in new.poses)<=20.+1e-6


def test_braking_prefix_is_never_extended(executor):
    new,status=_drive(executor,True,status='RETURN_GLOBAL_SMOOTH:BRAKING_PREFIX')
    assert 'return_tail_extension' not in status


def test_fitted_global_turn_keeps_bend_and_extends_aligned_tail(executor):
    n = executor
    n.global_follow_extension = True
    n.return_tail_extension = True
    n.state.pose.position.x = 12.
    n.state.twist.linear.x = 6.
    n.on_state(n.state)
    _return(n, status='FOLLOW_GLOBAL', length=15.)
    n.tick()
    status = json.loads(n.status_pub.msg.data)
    assert n.output.msg.valid and n.output.msg.target_speed_mps > 0., status
    assert status['return_tail_extension']['validation'] == 'VALID'
    assert n.output.msg.poses[-1].pose.position.x > 23.
