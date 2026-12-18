"""Stage2 uses actual GLOBAL safety, independent of advisory candidate slots."""
from dataclasses import replace
import numpy as np
import pytest
from morai_common.collision import collides,trajectory_collides
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.turn_connector import TurnSettings,bounded_curvature
from morai_navigation.maneuver_connector import ManeuverSettings


class WideRoad:
    def contains(self,points,yaw):return bool((np.abs(points[:,:,1])<20.).all())


def selector(reference=None,road=None,**kwargs):
    reference=np.c_[np.arange(0.,150.,.25),np.zeros(600)] if reference is None else reference
    return LocalRouteSelector(reference,road or WideRoad(),InspectionConfig(),**kwargs)


def inspect(e,pose,objects):
    return inspect_candidates(pose,objects,e.cfg,e.reference,reference_source='GLOBAL_PATH')


def obstacle(x=25.,y=0.,size=(4.,1.8,1.5),**kwargs):
    return dict(id=1,center=np.array([x,y,1.]),size=np.array(size),yaw=0.,**kwargs)


def test_raw_global_is_used_when_advisory_center_entry_and_flags_differ():
    e=selector();pose=np.array([0.,0.,0.,3.]);objects=[obstacle(y=5.)];result=inspect(e,pose,objects)
    # Advisory candidate3 is not the immutable rawGLOBAL geometry/occupancy.
    result['paths'][3]['obstacle_blocked']=True
    result['paths'][3]['xy'][:,1]+=3.
    output=e.update(result,pose,objects,0.,1)
    assert output['state']=='FOLLOW_GLOBAL' and output['path']['raw_global']
    assert np.max(np.abs(output['path']['xy'][:,1]))==0.
    assert output['speed_mps']>0. and e.pass_station is None
    assert result['global_path_safety']==dict(blocked=False,execution_valid=True,reason='VALIDATED',source='GLOBAL_PATH',evaluated_horizon_m=35.)


def test_actual_global_blockage_activates_checked_local_even_if_center_flag_is_old():
    e=selector();pose=np.array([0.,0.,0.,3.]);objects=[obstacle()];result=inspect(e,pose,objects)
    result['paths'][3]['obstacle_blocked']=False
    output=e.update(result,pose,objects,0.,1)
    assert result['global_path_safety']['blocked']
    assert output['state']=='FOLLOW_LOCAL' and abs(output['path']['offset'])>.1
    assert e.validate(output['path'],pose,objects)==(True,'VALIDATED')
    assert e.pass_station>25.


def test_predicted_global_crossing_counts_as_blocked_before_present_overlap():
    e=selector();pose=np.array([0.,0.,0.,3.]);objects=[obstacle(x=18.,y=7.,size=(1.,1.,1.),velocity=np.array([0.,-2.,0.]))]
    result=inspect(e,pose,objects);global_path=e.global_window(0.,35.)
    assert not collides(global_path['xy'],global_path['yaw'],objects,e.cfg)
    assert trajectory_collides(global_path['xy'],global_path['yaw'],objects,e.cfg,pose[3])
    e.update(result,pose,objects,0.,1)
    assert result['global_path_safety']['blocked']


def test_unblocked_geometry_failure_cannot_select_a_trackable_lateral_avoidance():
    angle=np.linspace(0.,4.,1000);reference=np.c_[7*np.sin(angle),7*(1-np.cos(angle))]
    class CircleRoad:
        def contains(self,p,y):return True
    e=selector(reference,CircleRoad(),turn_settings=TurnSettings(enabled=False),maneuver_settings=ManeuverSettings(enabled=False))
    pose=np.array([0.,-2.,0.,0.]);result=inspect(e,pose,[])
    # This is a deterministic oldselector counterexample: central local join
    # is untrackable, but two nonzero avoidance targets physically validate.
    assert not e.validate(dict(xy=result['paths'][3]['xy'],yaw=result['paths'][3]['yaw'],global_follow=False),pose,[])[0]
    assert any(e.validate(dict(xy=p['xy'],yaw=p['yaw'],global_follow=False),pose,[])[0] for p in result['paths'] if abs(p['offset_m'])>.1)
    output=e.update(result,pose,[],0.,1)
    assert not result['global_path_safety']['blocked']
    assert output['path'] is None and output['state']=='STOPPED' and e.pass_station is None


def test_sparse_right_angle_cannot_hide_xy_curvature_in_interpolated_route_yaw():
    reference=np.r_[np.c_[np.arange(0.,21.,3.),np.zeros(7)],np.c_[np.full(15,18.),np.arange(3.,48.,3.)]]
    e=selector(reference,turn_settings=TurnSettings(enabled=False),maneuver_settings=ManeuverSettings(enabled=False))
    pose=np.zeros(4);result=inspect(e,pose,[]);global_path=e.global_window(0.,35.)
    assert not bounded_curvature(global_path['xy'],global_path['yaw'],e.cfg.route_curvature_limit)
    output=e.update(result,pose,[],0.,1)
    assert result['global_path_safety']['reason']=='STEERING_LIMIT'
    assert not result['global_path_safety']['blocked'] and output['path'] is None


def test_road_invalid_clear_global_does_not_invent_a_lateral_avoidance():
    class RoadGap:
        def contains(self,p,y):return bool(((p[:,:,0]<18.)|(p[:,:,0]>32.)|(p[:,:,1]>2.2)).all())
    e=selector(road=RoadGap(),turn_settings=TurnSettings(enabled=False),maneuver_settings=ManeuverSettings(enabled=False))
    pose=np.zeros(4);result=inspect(e,pose,[])
    assert any(e.validate(dict(xy=p['xy'],yaw=p['yaw'],global_follow=False),pose,[])[0] for p in result['paths'] if abs(p['offset_m'])>.1)
    output=e.update(result,pose,[],0.,1)
    assert not result['global_path_safety']['blocked']
    assert result['global_path_safety']['reason']=='OUTSIDE_MAPPED_ROAD'
    assert output['path'] is None and e.pass_station is None


def test_clear_global_allows_checked_zero_offset_initial_rejoin_without_fabricated_blocker():
    e=selector();pose=np.array([0.,1.5,0.,0.]);result=inspect(e,pose,[])
    output=e.update(result,pose,[],0.,1)
    assert result['global_path_safety']['reason']=='ENTRY_MISMATCH' and not result['global_path_safety']['blocked']
    assert output['state']=='RETURN_GLOBAL' and output['path']['global_rejoin']
    assert output['path']['offset']==0. and e.pass_station is None
    assert e.validate(output['path'],pose,[])==(True,'VALIDATED')


def test_recalculating_advisory_paths_cannot_empty_safe_global_or_zero_speed():
    e=selector();pose=np.zeros(4);first=e.update(inspect(e,pose,[]),pose,[],0.,1)
    assert first['path']['raw_global']
    result=inspect(e,pose,[])
    for path in result['paths']:
        path['obstacle_blocked']=True;path['yaw'][:]=np.nan
    output=e.update(result,pose,[],.1,2)
    assert output['state']=='FOLLOW_GLOBAL' and output['path']['raw_global'] and output['speed_mps']>0.
    assert not result['global_path_safety']['blocked']


@pytest.mark.parametrize('fault',['input','source','nonfinite'])
def test_unknown_global_input_is_not_treated_as_clear(fault):
    e=selector();pose=np.zeros(4);result=inspect(e,pose,[])
    if fault=='input':result['input_valid']=False
    elif fault=='source':result['reference']['source']='TEMPORARY_HEADING'
    else:e.reference[30,0]=np.nan
    output=e.update(result,pose,[],0.,1)
    assert output['path'] is None and output['speed_mps']==0.
    assert result['global_path_safety']['blocked'] is None


def test_safe_committed_avoidance_is_held_until_passed_even_after_clear_scan():
    e=selector();pose=np.zeros(4);first=e.update(inspect(e,pose,[obstacle()]),pose,[obstacle()],0.,1)
    active=first['path'];i=np.argmin(abs(active['xy'][:,0]-7.));pose=np.r_[active['xy'][i],active['yaw'][i],3.]
    result=inspect(e,pose,[]);output=e.update(result,pose,[],.1,2)
    assert not result['global_path_safety']['blocked']
    assert output['state']=='FOLLOW_LOCAL' and output['path']['retained']
    assert e.pass_station>7. and e.validate(output['path'],pose,[])==(True,'VALIDATED')


def test_temporarily_empty_advisory_candidates_do_not_stop_safe_global():
    e=selector();pose=np.zeros(4);result=inspect(e,pose,[]);result['paths']=[]
    output=e.update(result,pose,[],0.,1)
    assert output['path']['raw_global'] and output['speed_mps']>0.
    assert result['paths']==[] and result['selected_index'] is None
