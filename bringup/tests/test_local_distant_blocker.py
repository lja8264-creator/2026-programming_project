"""Retain the selected local approach only while the blocked tail is distant."""
import numpy as np
import pytest
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_inspection import InspectionConfig

class Road:
    def contains(self, points, yaw):
        return bool((abs(points[:, :, 1]) < 8.).all())

def scene():
    ref=np.c_[np.arange(0., 160.25, .25), np.zeros(641)]
    core=LocalRouteSelector(ref,Road(),InspectionConfig(transition=16.),
        prefix_braking=(.85,1.),avoidance_distance_enabled=True)
    xy=np.c_[np.arange(0.,40.25,.25),np.full(161,2.6)]
    core.active=dict(xy=xy,yaw=np.zeros(len(xy)),offset=2.6,end_station=40.,global_follow=False)
    return core,np.array([0.,2.6,0.,3.])

def obstacle(x):
    return dict(id=7,center=np.array([x,2.6,1.]),size=np.array([4.,1.8,1.5]),yaw=0.)

def test_far_blocked_tail_retains_exact_checked_local_prefix():
    core,pose=scene(); objects=[obstacle(34.)]
    kept=core.committed(pose,objects,0.,40.)
    assert kept is not None and kept['braking_prefix'] and kept['window_limited']
    assert kept['local_approach_validation']['accepted']
    assert core.validate(kept,pose,objects)[0]
    assert kept['xy'][-1,0]<30.
    assert np.all(kept['xy'][:,1]==2.6)
    assert core.finite_prefix_speed(kept,pose,core.cfg.cruise_mps)>=pose[3]

@pytest.mark.parametrize('x,speed',[(12.,3.),(34.,12.),(0.,0.)])
def test_near_or_high_speed_blocker_does_not_hold_old_local_approach(x,speed):
    core,pose=scene();pose[3]=speed
    assert core.committed(pose,[obstacle(x)],0.,40.) is None

def test_local_approach_cannot_bypass_road_validation():
    core,pose=scene()
    core.road.contains=lambda *args: False
    assert core.committed(pose,[obstacle(34.)],0.,40.) is None


def test_two_metre_policy_retains_low_speed_local_approach_inside_avoidance_range():
    core,pose=scene();core.obstacle_follow_gap_m=2.;pose[3]=.5
    kept=core.committed(pose,[obstacle(12.)],0.,40.)
    assert kept is not None and kept['braking_prefix']
    assert core.validate(kept,pose,[obstacle(12.)])[0]
    assert core.finite_prefix_speed(kept,pose,core.cfg.cruise_mps)>.5


def test_two_metre_policy_still_rejects_unstoppable_and_current_hits():
    core,pose=scene();core.obstacle_follow_gap_m=2.;pose[3]=12.
    assert core.committed(pose,[obstacle(34.)],0.,40.) is None
    pose[3]=0.
    assert core.committed(pose,[obstacle(0.)],0.,40.) is None


def test_collision_endpoint_stops_at_bumper_gap_without_changing_unknown_windows():
    core,pose=scene();core.obstacle_follow_gap_m=2.;pose[3]=0.
    obstacle_x=12.;kept=core.committed(pose,[obstacle(obstacle_x)],0.,40.)
    assert kept is not None
    endpoint=kept['xy'][-1,0]
    reserve=2.-core.cfg.margin
    pose[0]=endpoint-reserve
    assert core.finite_prefix_speed(kept,pose,10.)==pytest.approx(0.,abs=1e-6)
    bumper_gap=obstacle_x-2.-pose[0]-core.cfg.front
    assert 2.<=bumper_gap<=2.5
    # Moving back slightly permits approach; no unconditional permission at speed.
    pose[0]-=.5
    assert core.finite_prefix_speed(kept,pose,10.)>0
    ordinary=dict(kept,braking_prefix=False)
    assert core.finite_prefix_speed(ordinary,pose,10.)==0


def test_static_leader_approach_with_pid_stops_near_two_metres_without_stop_pulses():
    from morai_navigation.checked_collision_prefix import checked_collision_prefix
    from morai_vehicle_interface.longitudinal_control import SpeedPID
    core,pose=scene();core.obstacle_follow_gap_m=2.;pose[3]=2.
    pid=SpeedPID();objects=[obstacle(34.)];path=core.active
    for i in range(600):
        prefix,cap,audit=checked_collision_prefix(path,pose,objects,core.cfg,
            core.validate,core.finite_prefix_speed,5.)
        assert prefix is not None, audit
        assert cap>0  # continuous speed targets; no intermediate stop request
        acceleration=pid.update(cap,pose[3],1+i*.05)
        pose[3]=max(0.,pose[3]+acceleration*.05)
        pose[0]+=pose[3]*.05
        if pose[3]<.005 and i>100:break
    assert pose[3]<.005
    assert 2.<=34.-2.-pose[0]-core.cfg.front<=2.5
