"""Exact first four revocations from the user-authorized MORAI replay."""
import json,sys,math,time,copy
from pathlib import Path
from dataclasses import fields
import numpy as np
import pytest,yaml
from rclpy.time import Time
from rosidl_runtime_py.set_message import set_message_fields
from vehicle_state_interface_msgs.msg import RoutePlan,CmdAndPoseVel,TrackedObstacles,LocalPlan,TrackedObstacle
from geometry_msgs.msg import PoseStamped,Point
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.narrow_global import checked_narrow_prefix
from morai_navigation.curve_speed_preview import CurveSpeedSettings
from morai_common.collision import collision_mask
from test_local_path_executor import executor
ROOT=Path(__file__).parents[1];sys.path.insert(0,str(ROOT/'tools'))
from replay_offroad_comfort_filter import decode_json_occupancy,yaw_from_quaternion
EVENTS=sorted((ROOT/'tests/fixtures/narrow_stop_events').glob('*.json'))


def event(path):
    d=json.loads(path.read_text());m=d['messages'];s=m['vehicle'];p=s['pose']['position']
    pose=np.array([p['x'],p['y'],yaw_from_quaternion(s['pose']['orientation']),s['twist']['linear']['x']])
    cfg=InspectionConfig(**{f.name:d['config'][f.name]for f in fields(InspectionConfig)if f.name in d['config']})
    ref=np.array(d['route']['xy']);rows=json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text())
    core=LocalRouteSelector(ref,LatticeRoad(rows,d['route']['link_ids'],cache_static_geometry=True),cfg,
        fixed_cruise_speed=True,prefix_braking=(.85,1.8),obstacle_follow_gap_m=2.)
    core.narrow_initial_curvature=d['feedback']['sent_curvature'];objects=decode_json_occupancy(m['safety'],d['captured_at_unix'])
    plan=m['candidate_plan'];xy=np.array([[p['pose']['position'][k]for k in ('x','y')]for p in plan['poses']])
    yaw=np.unwrap(np.array([yaw_from_quaternion(p['pose']['orientation'])for p in plan['poses']]))
    nearest=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)));begin=max(0,nearest-1)
    return d,core,pose,objects,dict(xy=xy[begin:],yaw=yaw[begin:],global_follow=True),rows


@pytest.mark.parametrize('path',EVENTS,ids=lambda p:p.stem)
def test_real_revocation_has_a_fully_checked_nonzero_prefix(path):
    d,core,pose,objects,source,_=event(path);original=source['xy'].copy()
    assert not core.validate(source,pose,objects)[0]
    prefix,cap,audit=checked_narrow_prefix(core,source,pose,objects,core.cfg.cruise_mps)
    assert prefix is not None and 0<cap<=2.5,audit
    assert core.validate(prefix,pose,objects)==(True,'VALIDATED')
    assert prefix['braking_prefix']and not prefix['terminal']
    assert audit['prefix_length_m']<audit['first_collision_station_m']
    np.testing.assert_array_equal(source['xy'],original)
    np.testing.assert_array_equal(prefix['xy'],original[:len(prefix['xy'])])


@pytest.mark.parametrize('path',EVENTS,ids=lambda p:p.stem)
def test_planner_uses_same_prefix_contract_for_real_revocation(path):
    _,core,pose,objects,_,_=event(path)
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    out=core.update(result,pose,objects,0.,0)
    assert out['path']is not None and out['speed_mps']>0.,out['reason']
    assert core.validate(out['path'],pose,objects)[0]


@pytest.mark.parametrize('path',EVENTS,ids=lambda p:p.stem)
@pytest.mark.parametrize('preview',['real','above_prefix'])
def test_real_executor_publishes_prefix_and_retains_it_across_slow_proposals(executor,path,preview,monkeypatch):
    d,core,pose,objects,source,rows=event(path);n=executor
    if preview=='above_prefix':
        import morai_navigation.local_path_executor as adapter
        monkeypatch.setattr(adapter,'curve_speed_preview',lambda *a:dict(limit_mps=5.,bend_detected=True))
    n.cfg=core.cfg;n.speed=60.;n.rows=rows;n.prefix_braking=(.85,1.8);n.obstacle_follow_gap_m=2.
    n.collision_prefix_enabled=True;n.retain_validated_geometry=True;n.road_geometry_cache_enabled=True
    params=yaml.safe_load((ROOT/'src/morai_bringup/config/lattice_follow.yaml').read_text())['local_path_executor']['ros__parameters']
    n.curve_preview_enabled=True;n.curve_reference_only=True
    n.curve_settings=CurveSpeedSettings(**{f.name:params['curve_'+f.name]for f in fields(CurveSpeedSettings)if 'curve_'+f.name in params})
    ns=n.get_clock().now().nanoseconds;clock=type('FrozenClock',(),{'now':lambda self:Time(nanoseconds=ns)})();n.get_clock=lambda:clock
    state=CmdAndPoseVel();set_message_fields(state,d['messages']['vehicle']);state.header.stamp=clock.now().to_msg();n.on_state(state)
    route=RoutePlan();route.header=copy.deepcopy(state.header);route.map_id=state.map_id;route.link_ids=d['route']['link_ids']
    for xy in d['route']['xy']:
        p=PoseStamped();p.header=copy.deepcopy(route.header);p.pose.position.x=float(xy[0]);p.pose.position.y=float(xy[1]);p.pose.orientation.w=1.;route.poses.append(p)
    n.on_route(route)
    occupancy=TrackedObstacles();set_message_fields(occupancy,d['messages']['safety']);occupancy.header.stamp=clock.now().to_msg()
    for ob in occupancy.objects:ob.last_observed_stamp=occupancy.header.stamp
    n.on_objects(occupancy)
    plan=LocalPlan();set_message_fields(plan,d['messages']['candidate_plan']);plan.header.stamp=clock.now().to_msg();plan.route_header=copy.deepcopy(route.header);plan.obstacle_stamp=occupancy.header.stamp
    n.on_candidate(plan);n.guard_feedback=dict(d['feedback'],stamp_s=ns/1e9,state_stamp_s=ns/1e9,sent_stamp_s=ns/1e9,sent_map_id=state.map_id)
    n.state_rx=n.objects_rx=n.guard_feedback_rx=time.monotonic();n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked,n.output.msg.status
    assert 0<n.output.msg.target_speed_mps<=2.5
    assert len(n.output.msg.poses)<len(plan.poses)
    # A fresh proposal with an unvalidated tail may age out; retain only the
    # prefix actually executed on current state and occupancy, then recheck it.
    plan.header.stamp=Time(nanoseconds=ns-int(.9e9)).to_msg();n.candidate_rx=time.monotonic()-.9
    n.state_rx=n.objects_rx=n.guard_feedback_rx=time.monotonic();n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked,n.output.msg.status
    blocker=TrackedObstacle();blocker.id=999;blocker.pose=copy.deepcopy(state.pose);blocker.size.x=2.;blocker.size.y=2.;blocker.size.z=2.
    blocker.last_observed_stamp=occupancy.header.stamp;blocker.occupied_footprint=[Point(x=float(pose[0]+x),y=float(pose[1]+y))for x,y in [(-1,-1),(1,-1),(1,1),(-1,1)]]
    occupancy.objects.append(blocker);n.on_objects(occupancy);n.state_rx=n.guard_feedback_rx=time.monotonic();n.tick()
    assert n.output.msg.blocked
