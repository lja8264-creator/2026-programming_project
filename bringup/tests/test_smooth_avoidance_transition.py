"""Speed-preserving lane changes, synthetic geometry/plant only."""
import math
import numpy as np
import pytest
from morai_navigation.lane_change_transition import transition_length
from morai_navigation.lattice_geometry import frenet_curve
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.follower_core import Follower
from morai_common.collision import collides
from morai_navigation.speed_profile import route_speed_limit


class Road:
    def contains(self,points,yaw):return bool((abs(points[:,:,1])<8.).all())


@pytest.mark.parametrize('offset',[.5,1.3,2.6,3.9,-2.6])
def test_fifty_kmh_transition_obeys_lateral_acceleration_and_jerk(offset):
    speed=50/3.6;length=transition_length(speed,offset)
    s=np.linspace(0,length,4001);xy=np.c_[s,np.zeros(len(s))]
    curve=frenet_curve(s,xy,np.zeros(len(s)),0.,0.,offset,length)
    a=np.gradient(np.gradient(curve[:,1],s),s)*speed**2
    jerk=np.gradient(a,s)*speed
    assert max(abs(a[10:-10]))<=1.501
    assert max(abs(jerk[10:-10]))<=2.001
    assert length>16.


def test_same_offset_at_low_speed_keeps_base_length_and_bad_policy_fails():
    assert transition_length(0.,2.6)==16.
    assert transition_length(5.,0.)==16.
    with pytest.raises(ValueError):transition_length(float('nan'),2.)
    with pytest.raises(ValueError):transition_length(10.,2.,lateral_jerk_mps3=0.)


def test_clear_global_lane_change_is_long_enough_to_preserve_fifty():
    length=transition_length(50/3.6,6.)
    s=np.arange(0.,length+.25,.25);base=np.c_[s,np.zeros(len(s))]
    xy=frenet_curve(s,base,np.zeros(len(s)),0.,0.,3.5,length)
    assert route_speed_limit(xy,50.,lateral_acceleration=1.5)>49.9
    short=frenet_curve(s,base,np.zeros(len(s)),0.,0.,3.5,20.)
    assert route_speed_limit(short,50.,lateral_acceleration=1.5)<30.


def test_fifty_kmh_kinematic_pass_and_return_without_stopping_or_entry_loss():
    speed=50/3.6;reference=np.c_[np.arange(0.,350.,.25),np.zeros(1400)]
    cfg=InspectionConfig(cruise_mps=speed,maximum_horizon_m=100.,horizon_time_s=8.)
    core=LocalRouteSelector(reference,Road(),cfg,fixed_cruise_speed=True,
        smooth_avoidance_enabled=True,avoidance_distance_enabled=True,prioritize_global_return=True)
    objects=[dict(id=1,center=np.array([80.,0.,1.]),size=np.array([4.,1.8,2.]),yaw=0.)]
    pose=np.array([0.,0.,0.,speed]);steer=0.;states=[];max_error=0.
    for k in range(1000):
        if k%2==0:
            report=inspect_candidates(pose,objects,core.cfg,reference,reference_source='GLOBAL_PATH')
            execution=core.update(report,pose,objects,k*.05,k+1)
            assert execution['path'] is not None,(pose,execution)
            assert execution['speed_mps']>=speed-.01
            path=execution['path']
            if not states or states[-1]!=execution['state']:states.append(execution['state'])
            follower=Follower(np.c_[path['xy'],np.zeros((len(path['xy']),2))],50.,sign=1.,
                curvature_lookahead=True,steering_rate_per_second=2.,terminal=False)
            follower.steer=steer
        _,steer,stop=follower.command(pose,0,.05)
        assert not stop and follower.reason!='ALIGN_STEERING'
        pose[:2]+=speed*np.array([math.cos(pose[2]),math.sin(pose[2])])*.05
        pose[2]+=speed/2.7*math.tan(steer*math.radians(36.25))*.05
        max_error=max(max_error,float(np.linalg.norm(path['xy']-pose[:2],axis=1).min()))
        assert not collides(pose[None,:2],pose[None,2],objects,core.cfg)
        if pose[0]>190.:break
    assert states==['FOLLOW_GLOBAL','FOLLOW_LOCAL','RETURN_GLOBAL','FOLLOW_GLOBAL']
    assert max_error<.5 and abs(pose[1])<.35
