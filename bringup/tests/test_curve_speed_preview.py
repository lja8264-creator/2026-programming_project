"""Bends slow before entry; straight cruise and smooth lane changes stay fast."""
import numpy as np
import pytest
from morai_navigation.curve_speed_preview import CurveSpeedSettings,curve_speed_preview


def path():
    straight=np.c_[np.arange(0.,60.,.25),np.zeros(240)]
    angle=np.arange(0.,1.2,.005)
    return np.vstack([straight,np.c_[60.+50*np.sin(angle),50*(1-np.cos(angle))]])


def test_bend_distance_propagates_positive_corner_target_backwards():
    xy=path();cfg=CurveSpeedSettings()
    far=curve_speed_preview(xy,[0.,0.,0.,50/3.6],50/3.6,cfg)
    near=curve_speed_preview(xy,[40.,0.,0.,10.],50/3.6,cfg)
    entry=curve_speed_preview(xy,[60.,0.,0.,6.],50/3.6,cfg)
    assert far['bend_detected'] and far['first_bend_distance_m']>55
    assert 0<entry['limit_mps']<=cfg.corner_speed_mps<near['limit_mps']<far['limit_mps']<=50/3.6
    assert entry['limit_mps']>0


def test_clear_straight_and_speed_sized_lane_change_keep_50():
    from morai_navigation.lane_change_transition import transition_length
    from morai_navigation.lattice_geometry import frenet_curve
    x=np.arange(0.,120.,.25);ref=np.c_[x,np.zeros(len(x))]
    assert curve_speed_preview(ref,[0.,0.,0.,50/3.6],50/3.6)['limit_mps']==50/3.6
    xy=frenet_curve(x,ref,np.zeros(len(x)),0.,0.,3.9,transition_length(50/3.6,3.9,16.))
    assert not curve_speed_preview(xy,[0.,0.,0.,50/3.6],50/3.6)['bend_detected']


def test_curve_behind_vehicle_does_not_hold_speed_forever():
    xy=path();xy=np.vstack([xy,xy[-1]+np.arange(.25,60.,.25)[:,None]*[np.cos(1.195),np.sin(1.195)]])
    p=xy[-20];r=curve_speed_preview(xy,[*p,1.195,8.],50/3.6)
    assert not r['bend_detected'] and r['limit_mps']==50/3.6


@pytest.mark.parametrize('xy,pose',[([[0,0],[0,0],[1,0]],[0,0,0,1]),([[0,0],[1,0]],[0,0,0,1]),([[0,0],[1,0],[2,0]],[0,0,0,float('nan')])])
def test_invalid_geometry_or_state_cannot_produce_speed_hint(xy,pose):
    with pytest.raises(ValueError):curve_speed_preview(xy,pose,50/3.6)


from test_local_path_executor import executor


def test_executor_applies_bend_cap_before_tracker_steers(executor):
    import copy,math,json
    from geometry_msgs.msg import PoseStamped
    n=executor;n.curve_preview_enabled=True;n.speed=50.;n.cfg.cruise_mps=50/3.6
    straight_reference=n.validator.reference.copy()
    class Road:
        def contains(self,*args):return True
    n.validator.road=Road()
    source=copy.deepcopy(n.candidate);source.target_speed_mps=50/3.6
    xy=path();yaw=np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0]));source.poses=[]
    for p,a in zip(xy,yaw):
        m=PoseStamped();m.header=copy.deepcopy(source.header);m.pose.position.x=float(p[0]);m.pose.position.y=float(p[1]);m.pose.orientation.z=math.sin(a/2);m.pose.orientation.w=math.cos(a/2);source.poses.append(m)
    route=copy.deepcopy(n.route);route.poses=copy.deepcopy(source.poses)
    n.on_route(route);n.validator.road=Road()
    n.state.twist.linear.x=10.;n.on_candidate(source);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked
    audit=json.loads(n.status_pub.msg.data)['curve_speed_preview']
    assert audit['first_bend_distance_m']>55
    assert 0<n.output.msg.target_speed_mps<=audit['limit_mps']<50/3.6
    assert source.target_speed_mps==50/3.6
    assert n.count_publishers('/vehicle/control_cmd')==0
    for phase in ('FOLLOW_LOCAL','RETURN_GLOBAL'):
        source.status=phase;n.on_candidate(source);n.tick()
        assert n.output.msg.valid
        assert json.loads(n.status_pub.msg.data)['curve_speed_preview']['bend_detected']
    n.validator.reference=straight_reference
    n.on_candidate(source);n.tick()
    assert n.output.msg.valid and json.loads(n.status_pub.msg.data).get('curve_speed_preview') is None
