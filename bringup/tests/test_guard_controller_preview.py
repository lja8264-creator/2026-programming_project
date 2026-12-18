"""Actual stopped-corner marker replay for controller-aware guard prediction.

No vehicle command publishers or simulator sockets are created. The actual
marker XY and recorded scan-time odometry reconstruct the saved zero-cap case.
"""
import json,math,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from nav_msgs.msg import Odometry
from vehicle_state_interface_msgs.msg import LidarObstacles
from rosidl_runtime_py.set_message import set_message_fields
from morai_common.occupancy import stamp_seconds
from morai_common.safety import VehicleEnvelope
from morai_navigation.scan_obstacle_buffer import ScanObstacleBuffer
from morai_navigation.guard_speed_preview import guard_speed_preview
from morai_navigation.pursuit_geometry import PurePursuitSettings,pursuit_geometry
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector

ROOT=Path(__file__).resolve().parents[1]
SNAPSHOT=ROOT/'verification/corner3_guard_deadlock.json'


def restore(kind,fields):
    message=kind();set_message_fields(message,fields);return message


@pytest.fixture(scope='module')
def actual_corner():
    if not SNAPSHOT.exists():pytest.skip('Recorded actual guard deadlock snapshot is not present')
    snapshot=json.loads(SNAPSHOT.read_text());messages=snapshot['messages']
    saved=messages['decision']['guard_speed_preview']
    requested=saved['samples'][-1]['entry_limit_mps']
    sensor_age=saved['deceleration_delay_reserve_m']/requested-.35
    buffer=ScanObstacleBuffer('mgeo_local')
    for odometry in snapshot['odometry_history']:buffer.add_pose(restore(Odometry,odometry))
    raw=restore(LidarObstacles,messages['raw'])
    objects=buffer.decode(raw,stamp_seconds(raw.header.stamp)+sensor_age)
    z=messages['vehicle']['pose']['position']['z']
    objects=[o for o in objects if o['center'][2]-o['size'][2]/2<=z+2.1 and o['center'][2]+o['size'][2]/2>=z+.1]
    marker=next(m for m in messages['markers']['markers'] if m['ns']=='lattice_candidates' and m['id']==3)
    xy=np.array([[p['x'],p['y']] for p in marker['points']])
    # This snapshot's generated yaw is recovered exactly: both its current
    # nominal curvature and the constraining interior peak match saved values.
    yaw=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    pose=np.array(messages['decision']['classification_inputs']['pose_m_rad_mps'])
    reference=np.array([[p['pose']['position'][a] for a in ('x','y')] for p in messages['route']['poses']])
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),messages['route']['link_ids'])
    validator=LocalRouteSelector(reference,road,InspectionConfig(front=3.5,rear=1.2,half_width=1.05))
    return SimpleNamespace(xy=xy,yaw=yaw,pose=pose,objects=objects,saved=saved,requested=requested,sensor_age=sensor_age,
        envelope=VehicleEnvelope(continuous_polygon_sweep=True),validator=validator,
        commanded_curvature=messages['safety_status']['commanded_curvature'],
        pursuit=PurePursuitSettings(curvature_lookahead=True,turn_preview_angle=.5,minimum_lookahead=1.2))


def preview(scene,*,objects=None,controller=True,measured_curvature=None):
    return guard_speed_preview(scene.xy,scene.yaw,scene.pose,scene.objects if objects is None else objects,
        scene.envelope,scene.requested,scene.sensor_age,measured_curvature=measured_curvature,
        pursuit_settings=scene.pursuit if controller else None,
        commanded_curvature=scene.commanded_curvature if controller else None)


def test_actual_marker_legacy_zero_is_reproduced_with_safe_full_geometry(actual_corner):
    scene=actual_corner
    assert scene.validator.validate(dict(xy=scene.xy,yaw=scene.yaw,global_follow=True),scene.pose,scene.objects)==(True,'VALIDATED')
    legacy=preview(scene,controller=False)
    assert legacy['speed_limit_mps']==0.
    assert legacy['nominal_curvature_at_vehicle']==pytest.approx(scene.saved['nominal_curvature_at_vehicle'],abs=1e-12)
    peak=legacy['samples'][1];recorded=scene.saved['samples'][1]
    assert peak['station_m']==pytest.approx(recorded['station_m'],abs=1e-12)
    assert peak['curvature']==pytest.approx(recorded['curvature'],abs=1e-12)
    assert peak['clearance_m']==recorded['clearance_m']==1.5


def test_actual_controller_preview_removes_geometric_arc_deadlock(actual_corner):
    scene=actual_corner;report=preview(scene)
    assert 0.<report['speed_limit_mps']<scene.requested
    assert report['live_guardian_required'] is True
    assert report['curvature_model']=='SHARED_PURE_PURSUIT'
    assert report['deceleration_delay_reserve_m']==pytest.approx(scene.saved['deceleration_delay_reserve_m'])
    arc=np.r_[0.,np.linalg.norm(np.diff(scene.xy,axis=0),axis=1).cumsum()]
    curvature=np.abs(np.gradient(scene.yaw,arc))
    geometry=pursuit_geometry(scene.xy,arc,curvature,0.,scene.pose,scene.pursuit)
    expected=math.tan(geometry.desired_steer*scene.pursuit.max_steer_rad)/scene.pursuit.wheelbase
    assert report['nominal_curvature_at_vehicle']==pytest.approx(expected,abs=1e-12)
    # A zero-time preview cannot instantly discard the actuator's held angle.
    cases=report['samples'][0]['controller_cases']
    assert any(case['curvature']==pytest.approx(scene.commanded_curvature) for case in cases)


def test_new_current_body_intrusion_still_caps_controller_preview_to_zero(actual_corner):
    scene=actual_corner;point=scene.pose[:2]+2.*np.array([math.cos(scene.pose[2]),math.sin(scene.pose[2])])
    intrusion=dict(id=100001,center=np.r_[point,1.],size=np.array([1.,1.,2.]),yaw=0.,velocity=np.zeros(2),
        polygon=point+np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]]),extra_padding=.25)
    objects=scene.objects+[intrusion]
    assert preview(scene,objects=objects)['speed_limit_mps']==0.
    assert scene.validator.validate(dict(xy=scene.xy,yaw=scene.yaw,global_follow=True),scene.pose,objects)==(False,'CURRENT_BODY_OCCUPIED')


def test_measured_bias_only_tightens_controller_preview(actual_corner):
    scene=actual_corner;nominal=preview(scene)
    for difference in (-.12,.12):
        measured=nominal['nominal_curvature_at_vehicle']+difference
        biased=preview(scene,measured_curvature=measured)
        assert biased['speed_limit_mps']<=nominal['speed_limit_mps']
        assert biased['curvature_bias']==pytest.approx(measured-scene.commanded_curvature)
        assert biased['samples'][0]['bias_adjusted_curvature']==pytest.approx(
            biased['samples'][0]['curvature']+measured-scene.commanded_curvature)


def test_positive_planner_preview_does_not_override_live_guardian_zero(actual_corner):
    from morai_navigation.path_tracker import PathTracker
    cap=preview(actual_corner)['speed_limit_mps'];assert cap>0.
    tracker=SimpleNamespace(safety_enabled=True,speed=30.,safety_rx=time.monotonic(),
        safety_status=dict(input_valid=True,emergency=False,emergency_latched=False,safe_speed_limit_mps=0.))
    live_limit=PathTracker.ready_safety(tracker)/3.6
    assert live_limit==0. and min(cap,live_limit)==0.
    for stop in ('emergency','emergency_latched'):
        tracker.safety_status[stop]=True
        with pytest.raises(ValueError,match='SAFETY'):PathTracker.ready_safety(tracker)
        tracker.safety_status[stop]=False
