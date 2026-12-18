"""Cancel a proposal which never became a real lane departure, with evidence.

These are ROS-free full selector/collision checks, not a visualization override.
"""
import copy
import json
import math

import numpy as np
import pytest

from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector


class Road:
    def contains(self,points,yaw):return bool((np.abs(points[:,:,1])<8.).all())


def obstacle(y=0.,seen=1.,source=47):
    return dict(id=1,source_id=source,center=np.array([25.,y,1.]),
        size=np.array([4.,1.8,1.5]),yaw=0.,last_observed=seen)


def update(selector,objects,now,scan=None,pose=None):
    pose=np.array([0.,0.,0.,0.] if pose is None else pose,float)
    result=inspect_candidates(pose,objects,selector.cfg,selector.reference,reference_source='GLOBAL_PATH')
    output=selector.update(result,pose,objects,now,now if scan is None else scan)
    json.dumps(result['unexecuted_avoidance'],allow_nan=False)
    return result,output


def start():
    ref=np.c_[np.arange(0.,200.,.25),np.zeros(800)]
    selector=LocalRouteSelector(ref,Road(),InspectionConfig())
    result,output=update(selector,[obstacle()],1.)
    assert output['state']=='FOLLOW_LOCAL' and output['path']['offset']<0.
    assert selector.pass_station>25.
    return selector


def move_original_clear(selector,pose=None):
    # Consecutive genuinely observed overlapping shapes associate the original
    # blocker as it moves out of the global swept body, while ego stays put.
    for y,t in [(.5,1.1),(1.,1.2),(1.5,1.3),(2.,1.4),(2.6,2.0),(3.,2.1)]:
        result,output=update(selector,[obstacle(y,t)],t,pose=pose)
    assert result['global_path_safety']['execution_valid']
    return result,output


def test_moved_observed_original_cancels_only_after_stable_global_confirmation():
    selector=start();result,output=move_original_clear(selector)
    assert output['state']=='FOLLOW_LOCAL' and not result['unexecuted_avoidance']['canceled']
    result,output=update(selector,[obstacle(3.,2.19)],2.19)
    assert output['state']=='FOLLOW_LOCAL'  # Three scans alone are insufficient.
    result,output=update(selector,[obstacle(3.,2.31)],2.31)
    assert output['state']=='FOLLOW_GLOBAL' and output['path'].get('raw_global')
    assert 'Cancel unexecuted avoidance' in output['reason']
    assert selector.pass_station is None and not selector.avoidance_blockers
    assert result['selected_index']==3 and result['paths'][3]['state']=='BLUE'
    assert result['unexecuted_avoidance']['canceled']
    assert selector.validate(output['path'],np.zeros(4),[obstacle(3.,2.31)])[0]


def test_duplicate_scan_cannot_supply_required_three_observations():
    selector=start();move_original_clear(selector)
    for t in [2.4,2.8,3.0]:
        result,output=update(selector,[obstacle(3.,2.1)],t,scan=2.1)
        assert output['state']=='FOLLOW_LOCAL'
    result,output=update(selector,[obstacle(3.,3.1)],3.1)
    assert output['state']=='FOLLOW_LOCAL'  # The callback pause reset the window.
    update(selector,[obstacle(3.,3.3)],3.3)
    result,output=update(selector,[obstacle(3.,3.5)],3.5)
    assert output['state']=='FOLLOW_GLOBAL' and result['unexecuted_avoidance']['canceled']


def test_future_observation_cannot_confirm_clear_even_with_distinct_scans():
    selector=start();move_original_clear(selector)
    for t in [2.2,2.4,2.6]:
        result,output=update(selector,[obstacle(3.,t+10.)],t)
        assert output['state']=='FOLLOW_LOCAL' and selector.unexecuted_scans==0
        assert not result['unexecuted_avoidance']['canceled']


@pytest.mark.parametrize('interruption',['pause','clock_backwards'])
def test_old_clear_window_cannot_survive_callback_pause_or_backward_clock(interruption):
    selector=start();move_original_clear(selector)
    if interruption=='pause':
        result,output=update(selector,[obstacle(3.,3.)],3.)
        assert result['unexecuted_avoidance']['confirmation_restarted_reason']=='CALLBACK_GAP'
        assert selector.unexecuted_scans==1
        times=[3.1,3.31]
    else:
        result,output=update(selector,[obstacle(3.,1.9)],1.9)
        assert result['unexecuted_avoidance']['reason']=='CONFIRMATION_TIME_INVALID'
        assert selector.unexecuted_scans==0
        times=[2.2,2.3,2.51]
    assert output['state']=='FOLLOW_LOCAL' and selector.pass_station is not None
    for t in times[:-1]:
        result,output=update(selector,[obstacle(3.,t)],t)
        assert output['state']=='FOLLOW_LOCAL'
    result,output=update(selector,[obstacle(3.,times[-1])],times[-1])
    assert output['state']=='FOLLOW_GLOBAL' and result['unexecuted_avoidance']['canceled']


def test_predicted_track_with_unchanged_last_observation_resets_clear_window():
    selector=start();move_original_clear(selector)
    for t in [2.4,2.6,3.]:
        result,output=update(selector,[obstacle(3.,2.1)],t)
        assert output['state']=='FOLLOW_LOCAL' and selector.unexecuted_scans==0
        assert result['unexecuted_avoidance']['reason']=='BLOCKER_NOT_OBSERVED_OR_NOT_ASSOCIATED'


def test_existing_pass_station_without_original_observation_cannot_be_canceled():
    selector=start();selector.avoidance_blockers={}
    for t in [2.,2.5,3.]:
        result,output=update(selector,[obstacle(3.,t)],t)
        assert output['state']=='FOLLOW_LOCAL'
        assert result['unexecuted_avoidance']['reason']=='BLOCKER_MEMORY_MISSING'


@pytest.mark.parametrize('case',['vanished','new_id','reused_id_far','unchanged_observation','missing_observation'])
def test_missing_or_unassociated_blocker_never_clears_pass_memory(case):
    selector=start();original_pass=selector.pass_station
    for t in [2.,2.2,2.5,3.]:
        objects=[] if case=='vanished' else [obstacle(3.,t)]
        if case=='new_id':objects[0]['source_id']=48
        if case=='reused_id_far':objects[0]['center'][0]=80.
        if case=='unchanged_observation':objects[0]['last_observed']=1.
        if case=='missing_observation':objects[0].pop('last_observed')
        result,output=update(selector,objects,t)
        assert output['state']=='FOLLOW_LOCAL'
        assert not result['unexecuted_avoidance']['canceled']
        assert selector.pass_station==original_pass and selector.avoidance_blockers


def test_actual_departure_is_sticky_even_if_ego_returns_before_passing_blocker():
    selector=start()
    # Choose a real point on the committed safe path beyond the existing .35m
    # departure threshold; this is not a hypothetical candidate endpoint.
    path=selector.active;i=next(i for i,y in enumerate(path['xy'][:,1]) if abs(y)>.4)
    pose=np.r_[path['xy'][i],path['yaw'][i],0.]
    update(selector,[obstacle(0.,1.05)],1.05,pose=pose)
    assert selector.avoidance_departed
    move_original_clear(selector)
    for t in [2.4,2.6,3.]:
        result,output=update(selector,[obstacle(3.,t)],t)
        assert not result['unexecuted_avoidance']['canceled']
        assert selector.pass_station is not None
        assert result['unexecuted_avoidance']['reason']=='ALREADY_DEPARTED'


def test_temporary_clear_then_obstruction_restarts_confirmation():
    selector=start();move_original_clear(selector)
    update(selector,[obstacle(2.0,2.2)],2.2)
    # Re-entering the collision envelope cancels the pending clear window.
    for t in [2.3,2.4]:
        result,output=update(selector,[obstacle(2.6,t)],t)
        assert output['state']=='FOLLOW_LOCAL'
    result,output=update(selector,[obstacle(3.,2.61)],2.61)
    assert output['state']=='FOLLOW_GLOBAL' and result['unexecuted_avoidance']['canceled']


def test_new_blocker_on_global_prevents_cancel_even_when_original_moved_clear():
    selector=start();move_original_clear(selector)
    for t in [2.4,2.6,3.]:
        original=obstacle(3.,t);other=obstacle(0.,t,source=48);other['id']=2;other['center'][0]=30.
        result,output=update(selector,[original,other],t)
        assert not result['global_path_safety']['execution_valid']
        assert not result['unexecuted_avoidance']['canceled'] and selector.pass_station is not None


def test_occupied_body_of_apparently_clear_center_line_is_still_rejected():
    selector=start();move_original_clear(selector)
    for t in [2.4,2.6,3.]:
        # The center line y=0 does not touch this small object, but the full
        # vehicle body does. Cancellation must retain the physical-body check.
        other=obstacle(1.,t,source=48);other.update(id=2,size=np.array([.1,.1,1.]))
        result,output=update(selector,[obstacle(3.,t),other],t)
        assert not result['global_path_safety']['execution_valid']
        assert not result['unexecuted_avoidance']['canceled']


@pytest.mark.parametrize('pose',[[0.,.3,0.,0.],[0.,0.,math.radians(9.),0.]])
def test_unaligned_ego_does_not_cancel(pose):
    selector=start();move_original_clear(selector,pose=pose)
    for t in [2.4,2.6,3.]:
        result,output=update(selector,[obstacle(3.,t)],t,pose=pose)
        assert not result['unexecuted_avoidance']['canceled'] and selector.pass_station is not None
