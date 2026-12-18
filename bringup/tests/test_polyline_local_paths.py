"""Explicit MORAI line policy matches displayed candidate contacts."""
import numpy as np
from dataclasses import replace
from morai_common.collision import collides
from morai_navigation.candidate_display import displayed_candidate
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector


class Road:
    def contains(self,points,yaw):return bool((np.abs(points[:,:,1])<7.).all())


def scene(line_mode=True,width=1.8):
    reference=np.c_[np.arange(0.,120.,.25),np.zeros(480)]
    cfg=InspectionConfig(transition=13.,polyline_local_paths=line_mode)
    core=LocalRouteSelector(reference,Road(),cfg,smooth_avoidance_enabled=True)
    objects=[dict(id=1,center=np.array([8.,0.,1.]),size=np.array([2.,width,1.5]),yaw=0.)]
    pose=np.zeros(4)
    result=inspect_candidates(pose,objects,cfg,reference,reference_source='GLOBAL_PATH')
    return core,result,pose,objects


def test_display_clear_candidate_becomes_the_exact_local_curve_in_opt_in_mode():
    core,result,pose,objects=scene()
    out=core.update(result,pose,objects,0.,1);path=out['path']
    assert path is not None and out['state']=='FOLLOW_LOCAL' and out['speed_mps']>0.
    assert not path['global_follow']
    selected=result['paths'][result['selected_index']]
    assert displayed_candidate(selected,objects)['state']=='BLUE'
    np.testing.assert_array_equal(path['xy'],selected['xy'])
    # This is an intentional policy difference, not a smaller vehicle box.
    assert collides(path['xy'],path['yaw'],objects,core.cfg)
    assert core.validate(path,pose,objects)==(True,'VALIDATED')
    standard=LocalRouteSelector(core.reference,core.road,replace(core.cfg,polyline_local_paths=False))
    assert standard.validate(path,pose,objects)==(False,'FULL_BODY_COLLISION')
    assert result['classification_basis']=='POLYLINE_OBSERVED_OUTLINE_CONTACT'


def test_full_width_line_obstruction_is_never_a_local_path():
    core,result,pose,objects=scene(width=40.)
    out=core.update(result,pose,objects,0.,1)
    assert out['path'] is None and out['speed_mps']==0.


def test_global_road_and_curvature_checks_keep_their_existing_policies():
    core,result,pose,objects=scene()
    assert core.validate(core.global_window(0.,35.),pose,objects)==(False,'FULL_BODY_COLLISION')
    out=core.update(result,pose,objects,0.,1);path=out['path']
    core.road=None
    assert core.validate(path,pose,objects)==(False,'MAPPED_ROAD_UNAVAILABLE')
    core.road=Road();path=dict(path,yaw=path['yaw'].copy());path['yaw'][2]+=.3
    assert core.validate(path,pose,objects)==(False,'STEERING_LIMIT')


def test_line_and_body_diagnostics_remain_distinct():
    core,result,pose,objects=scene()
    path=next(p for p in result['paths'] if not p['obstacle_blocked'] and p['body_sweep_blocked'])
    view=displayed_candidate(path,objects)
    assert view['state'] in ('BLUE','YELLOW') and not view['blocking_obstacle_ids']
    assert view['full_body_obstacle_blocked'] and view['full_body_blocking_obstacle_ids']==[1]
