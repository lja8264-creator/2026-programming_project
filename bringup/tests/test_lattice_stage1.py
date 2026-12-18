"""Manual stage-1 scenarios; no vehicle control or simulator UDP commands."""
import math
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import PoseStamped
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,TrackedObstacles,RoutePlan
from visualization_msgs.msg import Marker
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.inspection_road import InspectionRoadMap
from morai_navigation.lattice_inspector import LatticeInspector


class Road:
    def __init__(self,width=12.):self.width=width
    def contains(self,points,yaw):return bool((np.abs(points[:,:,1])<=self.width).all())


def box(x=20.,y=0.,length=4.,width=1.8):
    return dict(center=np.array([x,y,1.]),size=np.array([length,width,1.5]),yaw=0.)


def inspect(objects=(),**kwargs):
    return inspect_candidates([0.,0.,0.,0.],list(objects),road=Road(),**kwargs)


def test_no_global_path_stopped_and_empty_scene_is_yellow_and_center_selected():
    result=inspect()
    assert result['reference']['source']=='TEMPORARY_HEADING'
    assert len(result['paths'])==7 and all(p['state']=='YELLOW' for p in result['paths'])
    assert result['selected_index']==3 and not result['avoidance_required']
    assert result['safe_path_exists'] and result['validation_complete']
    for path in result['paths']:
        assert np.allclose(path['xy'][0],[0.,0.])
        assert np.linalg.norm(np.diff(path['xy'],axis=0),axis=1).max()<=.250001


@pytest.mark.parametrize('pose',[[10.,20.,math.pi/2,0.],[-4.,8.,-.8,5.],[50.,-3.,math.pi,12.]])
def test_manual_translation_heading_and_velocity_generate_fresh_forward_curves(pose):
    result=inspect_candidates(pose,[])
    forward=np.array([math.cos(pose[2]),math.sin(pose[2])]);left=np.array([-forward[1],forward[0]])
    for path in result['paths']:
        assert np.allclose(path['xy'][0],pose[:2])
        end=path['xy'][-1]-pose[:2]
        assert end@forward==pytest.approx(result['reference']['horizon_m'])
        assert end@left==pytest.approx(path['offset_m'])
    assert result['reference']['horizon_m']==pytest.approx(35.)


def test_center_obstacle_red_selects_one_blue_and_other_clear_candidates_stay_yellow():
    result=inspect([box()])
    assert result['paths'][3]['state']=='RED'
    assert sum(p['state']=='BLUE' for p in result['paths'])==1
    assert any(p['state']=='YELLOW' for p in result['paths'])
    assert result['paths'][result['selected_index']]['state']=='BLUE'
    assert result['status']=='AVOIDANCE_SELECTED'


@pytest.mark.parametrize('side',[-1.,1.])
def test_side_obstacle_marks_only_affected_candidates_and_keeps_clear_center(side):
    result=inspect([box(y=side*3.5)])
    assert result['selected_index']==3 and result['paths'][3]['state']=='YELLOW'
    assert any(p['state']=='RED' and p['offset_m']*side>0 for p in result['paths'])
    assert all(p['state']!='BLUE' for p in result['paths'])
    assert any(p['state']=='YELLOW' and p['offset_m']*side<0 for p in result['paths'])


def test_center_and_left_obstacles_choose_right_and_multiple_objects_are_independent():
    result=inspect([box(),box(y=3.5)])
    assert result['paths'][3]['state']=='RED'
    assert result['paths'][result['selected_index']]['offset_m']<0
    assert all(p['state']=='RED' for p in result['paths'] if p['offset_m']>=0)


def test_all_blocked_has_no_selected_path_and_no_safe_path_status():
    result=inspect([box(width=40.)])
    assert result['status']=='NO_SAFE_PATH' and result['selected_index'] is None
    assert not result['safe_path_exists'] and all(p['state']=='RED' for p in result['paths'])


def test_obstacle_outside_every_swept_body_does_not_turn_paths_blue():
    result=inspect([box(y=20.)])
    assert not result['avoidance_required'] and all(p['state']=='YELLOW' for p in result['paths'])


def test_removed_obstacle_restores_yellow_and_center_priority():
    first=inspect([box()]);clear=inspect(previous_selected=first['selected_index'])
    assert clear['selected_index']==3 and all(p['state']=='YELLOW' for p in clear['paths'])


def test_safe_previous_alternative_is_kept_until_it_becomes_unsafe():
    first=inspect([box()],previous_selected=5)
    assert first['selected_index']==5 and first['selection_reason'].startswith('KEEP_SAFE')
    changed=inspect([box(),box(y=3.5)],previous_selected=5)
    assert changed['selected_index']!=5
    assert changed['paths'][changed['selected_index']]['valid']


def test_vehicle_width_and_sample_sweep_block_line_clear_obstacle():
    cfg=InspectionConfig(step=.5)
    result=inspect([box(x=12.25,y=1.3,length=.01,width=.01)],cfg=cfg)
    assert result['paths'][3]['obstacle_blocked']  # Centerline y=0 never touches it.
    assert result['paths'][3]['sweep_padding_m']>=.5


def test_nominal_road_limits_do_not_turn_collision_clear_candidates_red():
    result=inspect_candidates([0.,0.,0.,0.],[],road=Road(1.75))
    assert result['paths'][3]['state']=='YELLOW'
    assert all(p['state']=='YELLOW' for p in result['paths'])
    assert not result['avoidance_required']


def test_global_curve_is_used_instead_of_heading_straight_line():
    angle=np.linspace(0.,1.2,200);global_path=np.column_stack([60*np.sin(angle),60*(1-np.cos(angle))])
    result=inspect(global_path=global_path)
    assert result['reference']['source']=='GLOBAL_PATH'
    assert result['paths'][3]['xy'][-1,1]>4.
    assert result['paths'][3]['xy'][0].tolist()==[0.,0.]
    assert result['paths'][3]['curvature_max']<.03


def test_invalid_global_reference_is_not_silently_treated_as_a_safe_heading_route():
    result=inspect(global_path=np.array([[30.,0.],[31.,0.],[32.,0.]]))
    assert result['reference']['source']=='GLOBAL_PATH_UNUSABLE'
    assert result['status']=='REFERENCE_UNAVAILABLE' and not result['input_valid']
    assert result['paths']==[]


def test_candidate_count_and_spacing_are_parameters():
    cfg=InspectionConfig(candidate_count=9,candidate_spacing_m=1.)
    result=inspect(cfg=cfg)
    assert len(result['paths'])==9 and result['selected_index']==4
    assert [p['offset_m'] for p in result['paths']]==list(np.arange(-4.,5.))
    with pytest.raises(ValueError):inspect(cfg=replace(cfg,candidate_count=8))


def test_missing_obstacles_never_mean_empty_safe_road_and_missing_bounds_are_explicit():
    invalid=inspect(input_error='Obstacle input missing/stale')
    assert invalid['status']=='INPUT_UNAVAILABLE' and not invalid['safe_path_exists']
    assert invalid['paths']==[]
    unbounded=inspect_candidates([0.,0.,0.,0.],[])
    assert not unbounded['road_check_performed'] and unbounded['classification_basis']=='DETECTED_OBSTACLE_OCCUPANCY_ONLY'
    assert unbounded['safe_path_exists'] is True
    row={'idx':'a','points':[[-5.,0.,0.],[100.,0.,0.]]}
    road,status=InspectionRoadMap([row]).for_pose(np.array([0.,0.,0.,0.]),25.)
    assert road is None and status.startswith('NOT_PERFORMED')


def test_predicted_crossing_without_current_occupancy_does_not_turn_candidates_red():
    crossing=box(x=10.,y=-8.);crossing['velocity']=np.array([0.,2.])
    moving=inspect_candidates([0.,0.,0.,2.],[crossing],road=Road())
    assert not moving['paths'][3]['obstacle_blocked']
    stopped=inspect_candidates([0.,0.,0.,0.],[crossing],road=Road())
    assert not stopped['paths'][3]['obstacle_blocked']
    assert stopped['motion_prediction_horizon_s']==0.


def test_crossing_map_link_boundary_retains_road_under_rear_body():
    from morai_navigation.lattice_core import vehicle_samples
    rows=[dict(idx='a',from_node_idx='n0',to_node_idx='n1',points=[[-10.,0.,0.],[0.,0.,0.]],width_start=3.5,width_end=3.5),
          dict(idx='b',from_node_idx='n1',to_node_idx='n2',points=[[0.,0.,0.],[100.,0.,0.]],width_start=3.5,width_end=3.5)]
    pose=np.array([.05,0.,0.,1.]);cfg=InspectionConfig();road,_=InspectionRoadMap(rows).for_pose(pose,25.)
    assert {'a','b'}<=road.allowed_links
    assert road.contains(vehicle_samples(pose[None,:2],pose[None,2],cfg,cfg.margin),pose[None,2])


def test_actual_spawn_map_curve_is_yellow_without_a_goal_instead_of_straight_red():
    import json
    from pathlib import Path
    rows=json.loads((Path(__file__).resolve().parents[1]/'src/morai_navigation/maps/katri/link_set.json').read_text())
    road_map=InspectionRoadMap(rows);pose=np.array([13.763546,1100.45056,1.07130495,0.])
    reference,links,metadata=road_map.local_reference(pose,30.)
    road,_=road_map.for_pose(pose,30.,links)
    result=inspect_candidates(pose,[],cfg=InspectionConfig(minimum_horizon_m=30.,maximum_horizon_m=30.),global_path=reference,road=road,reference_source='MAP_LOCAL')
    assert result['reference']['source']=='MAP_LOCAL' and result['reference']['horizon_m']==30.
    assert result['paths'][3]['state']=='YELLOW' and result['selected_index']==3
    delta=np.diff(reference,axis=0);angles=np.unwrap(np.arctan2(delta[:,1],delta[:,0]))
    assert np.ptp(angles)>.005


def test_automatic_map_reference_follows_an_actual_curve_without_a_goal():
    angle=np.linspace(-.4,1.8,441);xy=np.column_stack([40*np.sin(angle),40*(1-np.cos(angle)),np.zeros(len(angle))])
    mapper=InspectionRoadMap([dict(idx='curve',points=xy.tolist(),width_start=3.5,width_end=3.5)])
    pose=np.array([0.,0.,0.,0.]);ref,ids,_=mapper.local_reference(pose,30.);road,_=mapper.for_pose(pose,30.,ids)
    result=inspect_candidates(pose,[],global_path=ref,road=road,reference_source='MAP_LOCAL')
    assert result['paths'][3]['state']=='YELLOW' and result['selected_index']==3
    assert result['paths'][3]['xy'][-1,1]>9.


def test_off_global_lane_has_independent_local_candidates_and_obstacle_alternatives():
    rows=[]
    for key,y in [('a',0.),('b',5.),('c',10.)]:
        row=dict(idx=key,from_node_idx=key+'0',to_node_idx=key+'1',points=[[-10.,y,0.],[100.,y,0.]],width_start=5.,width_end=5.)
        if key=='b':row.update(can_move_left_lane=True,left_lane_change_dst_link_idx='c',can_move_right_lane=True,right_lane_change_dst_link_idx='a')
        rows.append(row)
    rclpy.init();node=LatticeInspector()
    try:
        node.roadmap=InspectionRoadMap(rows)
        node.state=CmdAndPoseVel();node.state.map_id=1
        node.reference=np.column_stack([np.arange(0.,100.),np.zeros(100)])
        pose=np.array([5.,5.,0.,0.])
        ref,links,source,progress,metadata=node.choose_reference(pose,30.)
        assert source=='MAP_LOCAL' and 'global_route_rejected_reason' not in metadata
        road,_=node.roadmap.for_pose(pose,30.,links)
        clear=inspect_candidates(pose,[],global_path=ref,road=road,reference_source=source)
        assert clear['paths'][3]['state']=='YELLOW' and clear['selected_index']==3
        blocked=inspect_candidates(pose,[box(x=25.,y=5.)],global_path=ref,road=road,reference_source=source)
        assert blocked['paths'][3]['state']=='RED'
        assert any(p['state']=='BLUE' for p in blocked['paths']) and blocked['selected_index'] is not None
        assert blocked['paths'][3]['blocking_obstacle_ids']==[0]
        node.reference=np.column_stack([np.arange(0.,5.),np.full(5,5.)])
        assert node.choose_reference(pose,30.)[2]=='MAP_LOCAL'  # Past the old route endpoint.
    finally:node.destroy_node();rclpy.shutdown()


@pytest.mark.parametrize('flag',['drive_enabled','auto_start'])
def test_stage1_launch_refuses_control_flags_before_creating_nodes(flag):
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'src/morai_bringup/launch/navigation.launch.py'
    spec=importlib.util.spec_from_file_location('stage1_launch_test',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    values=dict(map_path='',fixed_speed='false',max_speed_kmh='30.0',drive_enabled='false',auto_start='false',inspection_only='true')
    values[flag]='true'
    with pytest.raises(ValueError,match='manual inspection only'):
        module.start(SimpleNamespace(launch_configurations=values))


class Capture:
    def publish(self,message):self.message=message


def test_adapter_moves_markers_clears_old_ids_and_never_publishes_control():
    rclpy.init();node=LatticeInspector()
    try:
        node.roadmap=SimpleNamespace(for_pose=lambda *args:(Road(),'TEST_BOUNDS'))
        node.markers=Capture();node.reference_pub=Capture();node.selected_pub=Capture();node.status_pub=Capture()
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=node.get_clock().now().to_msg()
        state.map_id=1;state.status=CmdAndPoseVel.VALID;state.pose.orientation.w=1.;node.on_state(state)
        objects=TrackedObstacles();objects.header=state.header;objects.map_id=1;objects.valid=True;node.on_obstacles(objects)
        node.tick();assert node.last_report['yellow_count']==7 and node.last_report['selected_index']==3
        assert node.markers.message.markers[0].action==Marker.DELETEALL
        assert node.reference_pub.message.poses and node.selected_pub.message.poses
        state.pose.position.x=10.;state.pose.position.y=20.;state.pose.orientation.z=math.sin(.6);state.pose.orientation.w=math.cos(.6)
        node.on_state(state);node.tick()
        lines=[m for m in node.markers.message.markers if m.ns=='lattice_candidates']
        assert len(lines)==7 and all(m.points[0].x==10. and m.points[0].y==20. for m in lines)
        assert all(m.lifetime.sec or m.lifetime.nanosec for m in lines)
        topics=node.get_publisher_names_and_types_by_node(node.get_name(),node.get_namespace())
        assert not any(name in ('/vehicle/control_cmd','/planning/local_plan','/safety/safe_control_cmd') for name,_ in topics)
        node.objects_rx-=1.;node.tick()
        assert node.last_report['total_count']==0 and node.last_report['selected_index'] is None
        assert not node.selected_pub.message.poses
        node.state_rx-=1.;node.tick()
        assert node.last_report['total_count']==0 and len(node.markers.message.markers)==1
    finally:node.destroy_node();rclpy.shutdown()


def test_late_display_tracking_uses_fresh_scan_with_scan_time_pose_and_collision_checks():
    from nav_msgs.msg import Odometry
    from rclpy.time import Time as RosTime
    from vehicle_state_interface_msgs.msg import LidarObstacles,LidarObstacle
    rclpy.init();node=LatticeInspector()
    try:
        node.roadmap=SimpleNamespace(for_pose=lambda *args:(Road(),'TEST_BOUNDS'))
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=node.get_clock().now().to_msg()
        state.map_id=1;state.status=CmdAndPoseVel.VALID;state.pose.orientation.w=1.;node.on_state(state)
        now=node.get_clock().now().nanoseconds/1e9
        for t in (now-.2,now):
            pose=Odometry();pose.header.frame_id='mgeo_local';pose.child_frame_id='base_link'
            pose.header.stamp=RosTime(seconds=t).to_msg();pose.pose.pose.orientation.w=1.;node.scan_buffer.add_pose(pose)
        old=TrackedObstacles();old.header.frame_id='mgeo_local';old.header.stamp=RosTime(seconds=now-1.).to_msg();old.map_id=1;old.valid=True;node.on_obstacles(old)
        raw=LidarObstacles();raw.header.frame_id='base_link';raw.header.stamp=RosTime(seconds=now-.1).to_msg();raw.valid=True
        ob=LidarObstacle();ob.id=7;ob.center.x=25.;ob.center.z=1.;ob.size.x=4.;ob.size.y=1.8;ob.size.z=1.5;ob.orientation.w=1.
        raw.objects=[ob];node.on_raw(raw);node.tick()
        assert node.last_report['input_valid'] and node.last_report['obstacle_source']=='FRESH_SCAN_OCCUPANCY'
        assert node.last_report['red_count']>0 and node.last_report['blue_count']>0
        assert node.last_report['candidates'][3]['blocking_obstacle_ids']==[7]
        raw.valid=False;node.on_raw(raw);node.tick()
        assert node.last_report['total_count']==0 and not node.last_report['input_valid']
    finally:node.destroy_node();rclpy.shutdown()
