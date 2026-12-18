"""Distance boundaries, pair transitions, obstruction and frame invariance."""
import math
import numpy as np
import pytest
from morai_navigation.distance_candidate_selection import distance_pair,distance_selection
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector


class Road:
    def contains(self,points,yaw):return bool((np.abs(points[:,:,1])<8.).all())


def scene():
    ref=np.c_[np.arange(0.,150.,.25),np.zeros(600)]
    cfg=InspectionConfig(transition=13.,polyline_local_paths=True,distance_candidate_selection_enabled=True)
    return LocalRouteSelector(ref,Road(),cfg,smooth_avoidance_enabled=True)


def obstacle(gap,ident=1):
    return dict(id=ident,center=np.array([3.5+gap+1.,0.,1.]),size=np.array([2.,.15,1.5]),yaw=0.)


def update(core,gap,now=0.,extras=()):
    objects=[obstacle(gap),*extras];pose=np.zeros(4)
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    return result,core.update(result,pose,objects,now,int(now*10)+1)


@pytest.mark.parametrize('gap,expected',[(10.,(2,4)),(3.001,(2,4)),(3.,(2,4)),
    (2.999,(1,5)),(2.001,(1,5)),(2.,(1,5)),(1.999,(0,6)),(0.,(0,6))])
def test_exact_thresholds(gap,expected):
    assert distance_pair(gap)==expected


def test_hysteresis_suppresses_noise_but_changes_band_beyond_twenty_centimetres():
    core=scene();core.cfg.distance_candidate_hysteresis_m=.2
    for i,(gap,expected) in enumerate([(3.5,2),(2.99,2),(3.01,2),(2.81,2),(2.79,1),
            (2.01,1),(1.99,1),(1.81,1),(1.79,0),(2.1,0),(2.21,1),(3.1,1),(3.21,2)]):
        result,out=update(core,gap,i*.2)
        assert out['path'] is not None
        assert result['distance_candidate_selection']['preferred_indices'][0]==expected


@pytest.mark.parametrize('gap,allowed',[(3.,(2,4)),(2.,(1,5)),(1.9,(0,6))])
def test_selector_uses_requested_pair_and_reports_front_bumper_distance(gap,allowed):
    core=scene();result,out=update(core,gap)
    assert out['path'] is not None and out['state']=='FOLLOW_LOCAL'
    assert result['selected_index'] in allowed
    audit=result['distance_candidate_selection']
    assert audit['distance_m']==pytest.approx(gap)
    assert tuple(audit['preferred_indices'])==allowed
    assert audit['selected_index']==result['selected_index']


@pytest.mark.parametrize('gaps,expected',[((3.5,2.5,1.5),[2,1,0]),((1.5,2.5,3.5),[0,1,2])])
def test_band_change_replaces_a_still_valid_old_target(gaps,expected):
    core=scene();selected=[]
    for i,gap in enumerate(gaps):
        result,out=update(core,gap,i*.2)
        assert out['path'] is not None
        selected.append(result['selected_index'])
    assert selected==expected


def test_committed_avoidance_ignores_distance_band_changes_until_actual_contact():
    core=scene();core.cfg.retain_avoidance_until_blocked=True
    first=None
    for i,gap in enumerate((3.5,2.5,1.5,2.5,3.5)):
        result,out=update(core,gap,i*.2)
        assert result['selected_index']==2 and out['path'] is not None
        if first is None:first=out['path']['xy'].copy()
        else:
            np.testing.assert_array_equal(out['path']['xy'],first)
            assert result['distance_candidate_selection']['reason']=='RETAIN_VALIDATED_AVOIDANCE'
    result,out=update(core,1.5,1.2,extras=[probe(out['path'],10)])
    assert out['path'] is not None and result['selected_index']!=2


def test_committed_policy_still_returns_to_global_after_obstacle_is_passed():
    core=scene();core.cfg.retain_avoidance_until_blocked=True
    result,out=update(core,3.5)
    # A clear global route must retain the existing return state machine.
    for i in range(1,10):
        pose=np.array([25.,out['path']['xy'][-1,1],0.,2.])
        result=inspect_candidates(pose,[],core.cfg,core.reference,reference_source='GLOBAL_PATH')
        out=core.update(result,pose,[],i*.2,i)
        assert out['path'] is not None
        if out['state']=='RETURN_GLOBAL':break
    assert out['state']=='RETURN_GLOBAL'


def test_initial_committed_choice_uses_a_wider_pass_instead_of_sequential_inner_targets():
    core=scene();core.cfg.retain_avoidance_until_blocked=True;core.cfg.candidate_preferred_clearance_m=.3
    pose=np.zeros(4);objects=[dict(id=1,center=np.array([25.,0.,1.]),size=np.array([2.,2.2,1.5]),yaw=0.)]
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    out=core.update(result,pose,objects,0.,1)
    assert out['path'] is not None and result['selected_index'] in (1,5)
    assert result['distance_candidate_selection']['preferred_indices']==[2,4]
    assert result['distance_candidate_selection']['fallback_used']


def test_far_band_takes_precedence_over_old_straight_approach_rule():
    core=scene();core.avoidance_distance_enabled=True
    result,out=update(core,25.)
    assert out['state']=='FOLLOW_LOCAL' and result['selected_index'] in (2,4)
    assert result['distance_candidate_selection']['distance_m']==pytest.approx(25.)


def probe(path,ident):
    index=int(np.argmin(np.abs(path['xy'][:,0]-12.)))
    return dict(id=ident,center=np.r_[path['xy'][index],1.],size=np.array([.2,.2,1.]),yaw=0.)


def test_blocked_member_uses_the_other_member_of_the_pair():
    core=scene();base=inspect_candidates(np.zeros(4),[],core.cfg,core.reference,reference_source='GLOBAL_PATH')
    result,out=update(core,3.,extras=[probe(base['paths'][2],2)])
    assert out['path'] is not None and result['selected_index']==4


def test_two_blocked_preferred_members_use_the_next_pair_with_explicit_evidence():
    core=scene();base=inspect_candidates(np.zeros(4),[],core.cfg,core.reference,reference_source='GLOBAL_PATH')
    extras=[probe(base['paths'][i],i+10) for i in (2,4)]
    result,out=update(core,3.,extras=extras)
    assert out['path'] is not None and result['selected_index'] in (1,5)
    assert result['distance_candidate_selection']['fallback_used']
    assert result['distance_candidate_selection']['selected_group']==[1,5]
    assert out['reason']=='DISTANCE_FALLBACK: 1,5'


def test_unblocked_global_path_keeps_normal_center_following():
    core=scene();pose=np.zeros(4)
    result=inspect_candidates(pose,[],core.cfg,core.reference,reference_source='GLOBAL_PATH')
    out=core.update(result,pose,[],0.,1)
    assert out['state']=='FOLLOW_GLOBAL' and result['selected_index']==3
    assert not result['distance_candidate_selection']['active']


def test_gap_uses_object_outline_and_is_invariant_under_world_rotation():
    angle=.8;c,s=math.cos(angle),math.sin(angle);rotation=np.array([[c,-s],[s,c]])
    shift=np.array([100.,-50.]);obj=obstacle(2.5)
    obj['polygon']=np.array([[6.,-.1],[8.,-.1],[8.,.1],[6.,.1]])@rotation.T+shift
    pose=np.r_[shift,angle,0.]
    audit=distance_selection(pose,[obj],3.5)
    assert audit['distance_m']==pytest.approx(2.5)
    assert audit['preferred_indices']==[1,5]
    behind=dict(obj,polygon=np.array([[-8.,-.1],[-6.,-.1],[-6.,.1],[-8.,.1]])@rotation.T+shift)
    assert not distance_selection(pose,[behind],3.5)['active']


def test_policy_rejects_different_slot_count_and_invalid_distance():
    with pytest.raises(ValueError):InspectionConfig(candidate_count=9,distance_candidate_selection_enabled=True).validate()
    for gap in (-1.,float('nan'),float('inf')):
        with pytest.raises(ValueError):distance_pair(gap)


def test_all_lateral_lines_blocked_still_has_no_executable_path():
    core=scene();objects=[obstacle(3.)];objects[0]['size'][1]=40.
    result=inspect_candidates(np.zeros(4),objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    out=core.update(result,np.zeros(4),objects,0.,1)
    assert out['path'] is None and out['speed_mps']==0.
    assert result['distance_candidate_selection']['reason']=='ALL_LATERAL_CANDIDATES_UNAVAILABLE'


def test_fresh_execution_pose_checks_the_displayed_curve_without_rebuilding_it():
    core=scene();objects=[obstacle(3.)]
    result=inspect_candidates(np.zeros(4),objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    displayed={p['index']:p['xy'].copy() for p in result['paths']}
    pose=np.array([.1,0.,0.,0.])
    out=core.update(result,pose,objects,0.,1)
    assert out['path'] is not None
    np.testing.assert_array_equal(out['path']['xy'],displayed[result['selected_index']])
    assert out['path']['source_geometry']=='DISPLAYED_CANDIDATE'
