"""Return beats distance-pair retention only after a complete current proof."""
import copy
import numpy as np
import pytest
from test_swept_rejoin import scene,update
from test_distance_candidate_selection import Road
from morai_navigation.lattice_inspection import inspect_candidates


def follow_scene(fast=True):
    core,pose,objects=scene()
    core.cfg.fast_global_return_enabled=fast
    core.cfg.distance_candidate_selection_enabled=True
    core.cfg.polyline_local_paths=True
    core.cfg.retain_avoidance_until_blocked=True
    core.immediate_safe_return_enabled=True
    return core,pose,objects


def test_checked_return_preempts_distance_avoidance_on_the_first_scan_and_stays_fixed():
    core,pose,objects=follow_scene()
    result,out=update(core,pose,objects,0.,1)
    assert result['distance_candidate_selection']['active']
    assert out['state']=='RETURN_GLOBAL' and out['path']['swept_rejoin']
    assert result['priority_global_return']['fast_return_priority']
    assert result['priority_global_return']['confirmed_scans']<3
    world=out['path']['xy'].copy();end=out['path']['rejoin_end_station']
    result,kept=update(core,pose,objects,.2,2)
    assert result['distance_candidate_selection']['active'] and kept['state']=='RETURN_GLOBAL'
    np.testing.assert_array_equal(kept['path']['xy'],world)
    assert kept['path']['rejoin_end_station']==end


def test_disabled_policy_preserves_the_distance_priority():
    core,pose,objects=follow_scene(False)
    result,out=update(core,pose,objects,0.,1)
    assert result['distance_candidate_selection']['active']
    assert out['state']!='RETURN_GLOBAL'


def past_blocker(fast=True,speed=0.,swept=True):
    core,_,objects=scene(enabled=swept);core.road=Road()
    core.cfg.fast_global_return_enabled=fast;core.immediate_safe_return_enabled=True
    pose=np.array([30.,2.6,0.,speed]);x=np.arange(30.,90.,.25)
    core.active=dict(xy=np.c_[x,np.full(len(x),2.6)],yaw=np.zeros(len(x)),
        offset=2.6,end_station=x[-1],global_follow=False)
    return core,pose,objects


def test_fast_search_completes_a_valid_merge_sooner_than_the_old_transition():
    ends=[]
    for fast in (False,True):
        core,pose,objects=past_blocker(fast)
        result,out=update(core,pose,objects,0.,1)
        assert out['state']=='RETURN_GLOBAL'
        assert core.validate(out['path'],pose,core.rejoin_objects(objects))[0]
        ends.append(out['path']['rejoin_end_station'])
    assert ends[1]<ends[0]


def test_shorter_join_does_not_force_unnecessary_braking_when_a_longer_join_fits_speed():
    core,pose,objects=past_blocker(True,6.)
    result,out=update(core,pose,objects,0.,1)
    assert out['state']=='RETURN_GLOBAL'
    assert result['swept_global_rejoin']['entry_speed_cap_mps']>=pose[3]-.5
    assert result['priority_global_return']['preparing_speed_mps'] is None


def test_fresh_plain_central_join_after_passing_does_not_wait_three_scans():
    core,pose,objects=past_blocker(True,swept=False)
    result,out=update(core,pose,objects,0.,1)
    assert out['state']=='RETURN_GLOBAL' and out['path']['priority_return']
    assert not out['path'].get('swept_rejoin')
    assert result['priority_global_return']['immediate_safe_return']
    assert result['priority_global_return']['confirmed_scans']<3


@pytest.mark.parametrize('fault',['object','road','input','remembered'])
def test_fast_return_never_overrides_an_invalid_join(fault):
    core,pose,objects=follow_scene()
    wall=dict(id=8,center=np.array([25.,0.,1.]),size=np.array([2.,40.,2.]),yaw=0.)
    if fault=='object':objects.append(wall)
    if fault=='remembered':core.avoidance_blockers[('track',8)]=copy.deepcopy(wall)
    if fault=='road':core.road=None
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    if fault=='input':result['input_valid']=False
    out=core.update(result,pose,objects,0.,1)
    assert out['state']!='RETURN_GLOBAL'
    assert not result.get('priority_global_return',{}).get('fast_return_priority',False)
