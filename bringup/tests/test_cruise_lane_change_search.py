"""Long gentle lane changes first; close blockers retain checked short options."""
import numpy as np
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.speed_profile import local_speed_limit

class Road:
    def contains(self,*args):return True


def run(distance,speed=7.):
    ref=np.c_[np.arange(0.,320.,.25),np.zeros(1280)]
    cfg=InspectionConfig(cruise_mps=50/3.6,maximum_horizon_m=100.,horizon_time_s=8.)
    core=LocalRouteSelector(ref,Road(),cfg,fixed_cruise_speed=True,smooth_avoidance_enabled=True,
        early_avoidance_search_enabled=True,avoidance_distance_enabled=True,cruise_lane_change_enabled=True)
    pose=np.array([0.,0.,0.,speed]);objects=[dict(id=8,center=np.array([distance,0.,1.]),size=np.array([4.8,2.,2.]),yaw=0.)]
    result=inspect_candidates(pose,objects,cfg,ref,reference_source='GLOBAL_PATH')
    out=core.update(result,pose,objects,1.,1)
    return core,pose,objects,result,out


def test_roomy_change_is_sized_for_cruise_even_if_previous_maneuver_was_slow():
    core,pose,objects,result,out=run(70.)
    assert out['path'] is not None and out['state']=='FOLLOW_LOCAL'
    p=out['path'];assert p['transition_m']>55
    assert core.validate(p,pose,objects)[0]
    assert local_speed_limit(p['xy'],50.)>49.9
    assert result['global_path_safety']['evaluated_horizon_m']>80.
    assert result['paths'][result['selected_index']]['state']=='BLUE'


def test_close_blocker_uses_shorter_proven_curve_instead_of_waiting_for_long_one():
    core,pose,objects,result,out=run(22.,9.)
    assert out['path'] is not None and out['state']=='FOLLOW_LOCAL'
    assert out['path'].get('close_obstacle_transition')
    assert out['path']['transition_m']<55.
    assert core.validate(out['path'],pose,objects)[0]
    from dataclasses import replace
    from morai_common.collision import trajectory_collides
    assert not trajectory_collides(out['path']['xy'],out['path']['yaw'],objects,
        replace(core.cfg,margin=core.cfg.margin+.75),pose[3])
    assert result['paths'][result['selected_index']]['state']=='BLUE'
