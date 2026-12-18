from dataclasses import replace
import math
import numpy as np
import pytest

from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lane_change_transition import transition_length


class Road:
    def contains(self,points,yaw):return bool((np.abs(points[:,:,1])<10.).all())


def test_only_outer_slots_bend_earlier_with_same_start_targets_and_symmetry():
    old=inspect_candidates(np.zeros(4),[],InspectionConfig())
    cfg=InspectionConfig(outer_candidate_transition_scale=.9)
    new=inspect_candidates(np.zeros(4),[],cfg)
    for index,(a,b) in enumerate(zip(old['paths'],new['paths'])):
        np.testing.assert_allclose(b['xy'][0],a['xy'][0])
        np.testing.assert_allclose(b['xy'][-1],a['xy'][-1])
        assert b['offset_m']==a['offset_m'] and b['geometry_valid']
        if index in (0,6):
            assert b['transition_m']==pytest.approx(14.4)
            assert b['curvature_max']>a['curvature_max']*1.15
            assert abs(b['yaw'][0])<.01 and abs(b['yaw'][-1])<.001
        else:
            assert b['transition_m']==16.
            np.testing.assert_array_equal(b['xy'],a['xy'])
            np.testing.assert_array_equal(b['yaw'],a['yaw'])
            assert b['curvature_max']==a['curvature_max']
    np.testing.assert_allclose(new['paths'][0]['xy']*np.array([1.,-1.]),new['paths'][6]['xy'])
    assert cfg.max_curvature==.13 and cfg.margin==.25


def test_curved_reference_keeps_all_five_inner_candidates_exactly_unchanged():
    angles=np.linspace(0.,1.5,401);reference=np.c_[45*np.sin(angles),45*(1-np.cos(angles))]
    pose=np.array([0.,.2,.02,2.])
    old=inspect_candidates(pose,[],InspectionConfig(),reference)
    new=inspect_candidates(pose,[],InspectionConfig(outer_candidate_transition_scale=.9),reference)
    for i in range(1,6):np.testing.assert_array_equal(old['paths'][i]['xy'],new['paths'][i]['xy'])
    assert all(new['paths'][i]['curvature_max']>old['paths'][i]['curvature_max'] for i in (0,6))


def test_short_reference_is_not_compressed_beyond_its_existing_length():
    reference=np.c_[np.linspace(0,10,81),np.zeros(81)]
    old=inspect_candidates(np.zeros(4),[],InspectionConfig(),reference)
    new=inspect_candidates(np.zeros(4),[],InspectionConfig(outer_candidate_transition_scale=.9),reference)
    for a,b in zip(old['paths'],new['paths']):np.testing.assert_array_equal(a['xy'],b['xy'])


@pytest.mark.parametrize('scale',[0.,.7,1.1,float('nan')])
def test_invalid_outer_scale_is_rejected(scale):
    with pytest.raises(ValueError,match='outer'):InspectionConfig(outer_candidate_transition_scale=scale).validate()


def execution(speed,scale):
    reference=np.c_[np.arange(0.,350.,.25),np.zeros(1400)]
    cfg=InspectionConfig(outer_candidate_transition_scale=scale,maximum_horizon_m=100.,horizon_time_s=8.,cruise_mps=max(speed,30/3.6))
    pose=np.array([0.,0.,0.,speed])
    obstacle=dict(id=1,center=np.array([85. if speed>8 else 25.,0.,1.]),size=np.array([4.,4.4,1.5]),yaw=0.)
    core=LocalRouteSelector(reference,Road(),cfg,smooth_avoidance_enabled=True)
    report=inspect_candidates(pose,[obstacle],cfg,reference,reference_source='GLOBAL_PATH')
    result=core.update(report,pose,[obstacle],1.,1)
    return core,report,result,pose,[obstacle]


def test_selected_outer_execution_uses_shorter_transition_and_same_checked_blue_geometry():
    core,report,result,pose,obstacles=execution(0.,.9)
    assert result['path'] is not None and report['selected_index'] in (0,6)
    assert result['path']['transition_m']==pytest.approx(14.4)
    assert core.validate(result['path'],pose,obstacles)[0]
    np.testing.assert_array_equal(report['paths'][report['selected_index']]['xy'],result['path']['xy'])


def test_high_speed_outer_execution_retains_speed_aware_transition_constraints():
    speed=50/3.6
    _,old_report,old,_,_=execution(speed,1.)
    core,report,new,pose,obstacles=execution(speed,.9)
    assert old['path'] is not None and new['path'] is not None
    assert report['selected_index'] in (0,6)
    assert new['path']['transition_m']>=transition_length(speed,3.9,14.4)
    assert new['path']['transition_m']>16.
    np.testing.assert_array_equal(new['path']['xy'],old['path']['xy'])
    assert core.validate(new['path'],pose,obstacles)[0]


def test_outer_shape_change_does_not_override_occupied_path_classification():
    obstacle=dict(id=1,center=np.array([25.,0.,1.]),size=np.array([4.,40.,1.5]),yaw=0.)
    result=inspect_candidates(np.zeros(4),[obstacle],InspectionConfig(outer_candidate_transition_scale=.9))
    assert result['selected_index'] is None and all(p['obstacle_blocked'] for p in result['paths'])


def test_ros_adapter_reads_outer_slot_parameter_without_changing_common_transition():
    import rclpy
    from morai_navigation.lattice_inspector import LatticeInspector
    rclpy.init(args=['--ros-args','-p','outer_candidate_transition_scale:=0.9'])
    node=LatticeInspector()
    try:
        assert node.cfg.outer_candidate_transition_scale==.9
        assert node.cfg.transition==16. and node.cfg.candidate_spacing_m==1.3
    finally:node.destroy_node();rclpy.shutdown()


def test_center_first_contact_opens_shorter_slot_without_relaxing_curvature(monkeypatch):
    import morai_navigation.lattice_inspection as inspector
    cfg = InspectionConfig()
    obstacle = dict(id=3, center=np.array([11., 0., 1.]), size=np.array([4., 2., 1.5]), yaw=0.)
    adaptive = inspect_candidates(np.zeros(4), [obstacle], cfg)
    monkeypatch.setattr(inspector, 'contact_transition_lengths', lambda *args: ())
    fixed = inspect_candidates(np.zeros(4), [obstacle], cfg)
    assert all(p['obstacle_blocked'] for p in fixed['paths'])
    assert adaptive['paths'][3]['first_collision_distance_m'] == pytest.approx(5., abs=.25)
    for i in (0, 6):
        slot = adaptive['paths'][i]
        assert slot['index'] == i and slot['geometry_valid'] and not slot['obstacle_blocked']
        assert 13.1 < slot['transition_m'] < 13.3 and slot['curvature_max'] <= cfg.max_curvature
    assert adaptive['paths'][3]['obstacle_blocked']


def test_selector_rebuilds_contact_variant_and_limits_speed_on_checked_geometry():
    cfg = InspectionConfig(transition=24.)
    reference = np.c_[np.arange(0., 160., .25), np.zeros(640)]
    pose = np.zeros(4)
    scene = [dict(id=3, center=np.array([12.5, 0., 1.]), size=np.array([4., 2., 1.5]), yaw=0.)]
    core = LocalRouteSelector(reference, Road(), cfg, fixed_cruise_speed=True)
    report = inspect_candidates(pose, scene, cfg, reference)
    result = core.update(report, pose, scene, 1., 1)
    path = result['path']
    assert path['contact_transition'] and path['transition_m'] < cfg.transition
    assert core.validate(path, pose, scene)[0]
    shown = report['paths'][report['selected_index']]
    np.testing.assert_array_equal(shown['xy'], path['xy'])
    assert 0. < result['speed_mps'] < cfg.cruise_mps
    assert result['speed_mps'] ** 2 * shown['curvature_max'] <= 1.5 + 1e-8
