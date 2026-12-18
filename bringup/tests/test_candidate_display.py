"""RViz red requires actual line contact; execution keeps its own body sweep."""
import copy
import math
import numpy as np
import pytest

from morai_navigation.candidate_display import displayed_candidate, line_contact_station, observed_outline
from morai_navigation.lattice_inspection import InspectionConfig, inspect_candidates


def box(x=10., y=0., width=2., padding=0.):
    return dict(id=7, center=np.array([x, y, 1.]), size=np.array([2., width, 2.]),
                yaw=0., extra_padding=padding)


@pytest.mark.parametrize('gap', [.001, .1, .5])
def test_nearby_line_remains_yellow_even_when_body_sweep_is_blocked(gap):
    ob=box(y=1.+gap)
    result=inspect_candidates(np.zeros(4), [ob], InspectionConfig())
    path=result['paths'][3]
    assert path['obstacle_blocked']
    view=displayed_candidate(path, [ob])
    assert view['state']=='YELLOW' and not view['blocking_obstacle_ids']
    assert view['full_body_obstacle_blocked'] and view['full_body_blocking_obstacle_ids']==[7]
    assert path['state']=='RED'  # Pure display conversion cannot alter selection.


@pytest.mark.parametrize('y', [0., 1., -1.])
def test_crossing_or_touching_outline_is_red_including_between_samples(y):
    poly=observed_outline(box())
    station=line_contact_station(np.array([[0.,y],[20.,y]]), poly)
    assert station==pytest.approx(9.)


def test_inflated_uncertainty_does_not_expand_display_outline():
    ob=box(y=3., padding=5.)
    assert line_contact_station(np.array([[0.,0.],[20.,0.]]), observed_outline(ob)) is None


def test_detected_polygon_is_used_instead_of_its_larger_bounding_box():
    ob=box();ob['polygon']=np.array([[9.,.5],[11.,.5],[10.,1.]])
    assert line_contact_station(np.array([[0.,0.],[20.,0.]]), observed_outline(ob)) is None


def test_contact_at_start_or_along_edge_is_included():
    poly=observed_outline(box())
    assert line_contact_station(np.array([[10.,0.],[10.5,0.]]),poly)==0.
    assert line_contact_station(np.array([[10.,1.],[12.,1.]]),poly)==0.
    assert line_contact_station(np.array([[11.,1.],[12.,1.]]),poly)==0.


@pytest.mark.parametrize('angle', [.7, -math.pi/2])
def test_contact_is_invariant_under_rotation_and_translation(angle):
    c,s=math.cos(angle),math.sin(angle);rotation=np.array([[c,-s],[s,c]])
    shift=np.array([50.,-20.]);poly=observed_outline(box())@rotation.T+shift
    xy=np.array([[0.,0.],[20.,0.]])@rotation.T+shift
    assert line_contact_station(xy,poly)==pytest.approx(9.)


def test_display_keeps_selected_blue_when_line_is_clear_and_does_not_mutate_arrays():
    path=inspect_candidates(np.zeros(4), [], InspectionConfig())['paths'][3]
    path['state']='BLUE';before=copy.deepcopy(path)
    view=displayed_candidate(path,[box(y=3.)])
    assert view['state']=='BLUE'
    np.testing.assert_array_equal(path['xy'],before['xy'])
    assert path['state']==before['state'] and path['blocking_obstacle_ids']==before['blocking_obstacle_ids']


def test_rviz_adapter_publishes_yellow_for_near_miss_and_retains_body_diagnostics():
    import rclpy
    from vehicle_state_interface_msgs.msg import CmdAndPoseVel
    from morai_navigation.lattice_inspector import LatticeInspector, COLORS
    class Capture:
        def publish(self, message):
            self.message=message
    rclpy.init()
    node=LatticeInspector()
    try:
        node.markers=Capture();node.reference_pub=Capture();node.selected_pub=Capture();node.status_pub=Capture()
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local'
        state.header.stamp=node.get_clock().now().to_msg();state.map_id=1
        state.status=CmdAndPoseVel.VALID;state.pose.orientation.w=1.;node.on_state(state)
        ob=box(y=1.1)
        result=inspect_candidates(np.zeros(4),[ob],node.cfg)
        assert result['paths'][3]['state']=='RED'
        node.publish(result,state.header.stamp,[ob],'TEST')
        marker=next(m for m in node.markers.message.markers if m.ns=='lattice_candidates' and m.id==3)
        assert (marker.color.r,marker.color.g,marker.color.b)==pytest.approx(COLORS['YELLOW'])
        item=node.last_report['candidates'][3]
        assert item['state']=='YELLOW' and item['full_body_obstacle_blocked']
        assert not item['blocking_obstacle_ids'] and item['full_body_blocking_obstacle_ids']==[7]
        assert result['paths'][3]['state']=='RED'
    finally:
        node.destroy_node();rclpy.shutdown()
