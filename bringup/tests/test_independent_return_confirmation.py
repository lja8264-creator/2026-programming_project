"""Independent fresh input proof survives slow search, but never new obstacles."""
import numpy as np
from test_swept_rejoin import scene,update
from morai_navigation.return_confirmation import ReturnConfirmation


def test_slow_planning_does_not_reset_separately_validated_return():
    core,pose,objects=scene();gate=ReturnConfirmation();core.external_return_confirmation=gate
    result,out=update(core,pose,objects,0.,1)
    assert not result['priority_global_return']['confirmed']
    for now,scan in [(0.,1),(.1,2),(.2,3),(.31,4),(.36,4)]:gate.observe(pose,objects,now,scan)
    result,out=update(core,pose,objects,.4,5)
    assert result['priority_global_return']['independent_scan_confirmation']
    assert result['priority_global_return']['confirmed']
    assert out['state']=='RETURN_GLOBAL'
    assert core.validate(out['path'],pose,objects)[0]


def test_new_blocker_and_invalid_inputs_revoke_independent_proof():
    core,pose,objects=scene();gate=ReturnConfirmation();core.external_return_confirmation=gate
    update(core,pose,objects,0.,1)
    for now,scan in [(0.,1),(.15,2),(.31,3)]:gate.observe(pose,objects,now,scan)
    assert gate.ready(core,.32)[0] is not None
    wall=dict(id=8,center=np.array([28.,0.,1.]),size=np.array([2.,40.,2.]),yaw=0.)
    gate.observe(pose,objects+[wall],.35,4)
    assert gate.ready(core,.36)[0] is None
    gate.offer(core,core.pending_return,.37);gate.invalidate(.38)
    assert gate.ready(core,.39)[0] is None


def test_duplicates_expired_proof_and_changed_owner_do_not_grant_permission():
    core,pose,objects=scene();gate=ReturnConfirmation();core.external_return_confirmation=gate
    update(core,pose,objects,0.,1)
    for now in [0.,.1,.2,.31]:gate.observe(pose,objects,now,1)
    assert gate.ready(core,.32)[0] is None
    for now,scan in [(.4,2),(.5,3),(.6,4)]:gate.observe(pose,objects,now,scan)
    assert gate.ready(core,.61)[0] is not None
    assert gate.ready(core,.8)[0] is None
    other,_,_=scene();assert gate.ready(other,.61)[0] is None
    gate.clear();assert gate.ready(core,.61)[0] is None


def test_front_obstacle_searches_lane_change_before_far_approach_hold():
    from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
    from morai_navigation.local_route_core import LocalRouteSelector
    class Road:
        def contains(self,*args):return True
    ref=np.c_[np.arange(0.,240.,.25),np.zeros(960)]
    cfg=InspectionConfig(cruise_mps=50/3.6,maximum_horizon_m=100.,horizon_time_s=8.)
    core=LocalRouteSelector(ref,Road(),cfg,fixed_cruise_speed=True,smooth_avoidance_enabled=True,
        avoidance_distance_enabled=True,early_avoidance_search_enabled=True)
    pose=np.array([0.,0.,0.,10.])
    objects=[dict(id=8,center=np.array([60.,0.,1.]),size=np.array([4.,2.,2.]),yaw=0.)]
    r=inspect_candidates(pose,objects,cfg,ref,reference_source='GLOBAL_PATH')
    out=core.update(r,pose,objects,1.,1)
    assert r['obstacle_interaction']['approach_allowed']
    assert out['state']=='FOLLOW_LOCAL' and abs(out['path']['offset'])>.1
    assert core.validate(out['path'],pose,objects)[0]
    assert r['paths'][r['selected_index']]['state']=='BLUE'
