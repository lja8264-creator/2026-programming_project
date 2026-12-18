"""Small within-lane searches retain every original execution safety gate."""
from dataclasses import replace
import numpy as np
import pytest
from morai_common.collision import collides
from morai_navigation.lattice_core import LatticeConfig,plan,vehicle_samples


class Road:
    def __init__(self,half_width=1.75):self.half_width=half_width
    def contains(self,p,y):return bool((abs(p[:,:,1])<=self.half_width).all())


def fixture():
    reference=np.c_[np.arange(0.,100.,.25),np.zeros(400)]
    cfg=LatticeConfig(horizon=35.,offsets=tuple((np.arange(7)-3)*1.3))
    wall=dict(id=17,center=np.array([24.,-1.8,1.]),size=np.array([6.,.3,2.]),yaw=0.,extra_padding=.15)
    return reference,cfg,wall


def test_central_refinement_finds_smallest_checked_correction_without_reducing_margin():
    reference,cfg,wall=fixture();road=Road();pose=np.zeros(4)
    before=plan(reference,pose,[wall],road,replace(cfg,lateral_refinement=False),road_clearance=0.)
    assert before['selected'] is None
    assert before['paths'][3]['reason']=='collision'
    assert all(p['reason']=='road boundary' for i,p in enumerate(before['paths']) if i!=3)
    after=plan(reference,pose,[wall],road,cfg,road_clearance=0.)
    selected=after['selected']
    assert selected is not None and selected['offset']==pytest.approx(.25)
    assert selected['nominal_offset']==0. and len(after['paths'])==7
    assert cfg.margin==.25 and cfg.step==.25
    assert not collides(selected['xy'],selected['yaw'],[wall],cfg)
    assert road.contains(vehicle_samples(selected['xy'],selected['yaw'],cfg),selected['yaw'])


def test_refinement_does_not_hide_actual_full_lane_obstacle_or_expand_road():
    reference,cfg,wall=fixture();pose=np.zeros(4)
    blocker=dict(wall,center=np.array([24.,0.,1.]),size=np.array([6.,12.,2.]))
    assert plan(reference,pose,[blocker],Road(),cfg,road_clearance=0.)['selected'] is None
    assert plan(reference,pose,[wall],Road(1.05),cfg,road_clearance=0.)['selected'] is None


def test_terminal_candidate_keeps_exact_goal_even_when_lateral_refinement_would_fit():
    reference,cfg,wall=fixture();reference=reference[reference[:,0]<=30.]
    result=plan(reference,np.zeros(4),[wall],Road(),cfg,road_clearance=0.)
    assert result['terminal'] and result['selected'] is None
    assert len(result['paths'])==1 and result['paths'][0]['offset']==0.
    assert np.array_equal(result['paths'][0]['xy'][-1],reference[-1])


def test_each_refined_trial_obeys_target_limit():
    reference,cfg,wall=fixture()
    result=plan(reference,np.zeros(4),[wall],Road(),replace(cfg,target_limit=.1),road_clearance=0.)
    assert result['selected'] is None
    assert not any(p['valid'] and p['selectable'] for p in result['paths'])


def test_disallowed_first_refinement_does_not_hide_a_later_in_bound_trial():
    reference,cfg,wall=fixture();wall=dict(wall,center=np.array([24.,3.,1.]))
    cfg=replace(cfg,offsets=(1.3,),target_limit=.9)
    result=plan(reference,np.zeros(4),[wall],Road(5.),cfg,road_clearance=0.)
    # 1.3 collides; 1.05 would be clear but outside the allowed target limit.
    # The next .8 trial must still be searched and independently validated.
    assert result['selected']['offset']==pytest.approx(.8)
    assert result['selected']['nominal_offset']==1.3


def test_clear_center_is_not_refined_or_moved_without_a_rejection():
    reference,cfg,_=fixture()
    result=plan(reference,np.zeros(4),[],Road(),cfg,road_clearance=0.)
    assert result['selected']['offset']==0.
    assert 'nominal_offset' not in result['selected']
