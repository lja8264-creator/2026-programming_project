import base64,gzip,json,math
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
from rclpy.serialization import deserialize_message
from vehicle_state_interface_msgs.msg import RoutePlan,CmdAndPoseVel,TrackedObstacles
from morai_common.occupancy import decode_occupancy
from morai_navigation.lattice_core import projection
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.smooth_return import return_speed_limit,curvature_samples
from morai_navigation.plan_contract import path_status,smooth_return,global_reference
ROOT=Path(__file__).resolve().parents[1]


def recorded():
    data=json.loads(gzip.decompress((ROOT/'tests/fixtures/smooth_return_stop_20261111.json.gz').read_bytes()))
    route=deserialize_message(base64.b64decode(data['route']),RoutePlan)
    state=deserialize_message(base64.b64decode(data['state']),CmdAndPoseVel)
    msg=deserialize_message(base64.b64decode(data['objects']),TrackedObstacles)
    objects,_=decode_occupancy(msg,msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,msg.header.frame_id,msg.map_id)
    q=state.pose.orientation;pose=np.array([state.pose.position.x,state.pose.position.y,
        math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z),max(0.,state.twist.linear.x)])
    ref=np.array([[p.pose.position.x,p.pose.position.y]for p in route.poses])
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),list(route.link_ids),cache_static_geometry=True)
    cfg=InspectionConfig(smooth_global_return_enabled=True,global_entry_distance_m=1.,global_entry_heading_rad=.4,
        maximum_horizon_m=100.,horizon_time_s=8.,cruise_mps=60/3.6)
    core=LocalRouteSelector(ref,road,cfg,fixed_cruise_speed=True,prioritize_global_return=True,
        smooth_avoidance_enabled=True,swept_rejoin_enabled=True,continuous_return_enabled=True,
        immediate_safe_return_enabled=True,prefix_braking=(.85,1.2))
    return core,pose,objects


def update(core,pose,objects,now=0.,scan=1):
    report=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    return report,core.update(report,pose,objects,now,scan)


def test_recorded_clear_road_kink_gets_full_smooth_return_and_keeps_original_goal():
    core,pose,objects=recorded();saved=core.reference.copy();station,*_=projection(saved,pose)
    assert core.validate(core.global_window(station,35.),pose,[])[1]=='STEERING_LIMIT'
    result,out=update(core,pose,objects)
    assert out['state']=='RETURN_GLOBAL'and out['speed_mps']>1.,out
    path=out['path'];assert path['smooth_return']and path['world_rejoin']
    assert core.validate(path,pose,objects)==(True,'VALIDATED')
    assert np.linalg.norm(path['xy'][0]-pose[:2])<1e-8
    assert np.array_equal(core.reference,saved)
    assert path['terminal']and np.linalg.norm(path['xy'][-1]-saved[-1])<1e-8
    assert path_status(out['state'],path)=='RETURN_GLOBAL_SMOOTH'
    assert smooth_return(path_status(out['state'],path))and not global_reference(path_status(out['state'],path))


def test_repeated_updates_retain_the_same_world_return_curve():
    core,pose,objects=recorded();_,out=update(core,pose,objects);path=out['path'];points=path['xy'].copy();end=path['rejoin_end_station']
    for k in range(1,4):
        _,out=update(core,pose,objects,k*.2,k+1)
        assert out['path']['smooth_return']and out['path']['rejoin_end_station']==end
        np.testing.assert_array_equal(out['path']['xy'],points)


def test_new_and_remembered_intrusion_still_reject_return():
    core,pose,objects=recorded();_,out=update(core,pose,objects);path=out['path'];point=path['xy'][25]
    ob=dict(id=999,center=np.r_[point,1.],size=np.array([1.,1.,1.]),yaw=0.)
    assert core.validate(path,pose,objects+[ob])==(False,'FULL_BODY_COLLISION')
    core.avoidance_blockers={('track',999):ob}
    assert core.validate(path,pose,core.rejoin_objects(objects))==(False,'FULL_BODY_COLLISION')


class WideRoad:
    def contains(self,*args):return True


def circular(k):
    s=np.arange(0.,5.01,.05);r=1/k
    return dict(xy=np.c_[r*np.sin(s/r),r*(1-np.cos(s/r))],yaw=s/r,smooth_return=True,world_rejoin=True)


def test_low_speed_tight_return_uses_physical_limit_and_curvature_speed_cap():
    cfg=InspectionConfig(smooth_global_return_enabled=True);ref=np.c_[np.arange(0.,40.,.25),np.zeros(160)]
    core=LocalRouteSelector(ref,WideRoad(),cfg);pose=np.array([0.,0.,0.,0.]);path=circular(.18)
    assert core.validate(path,pose,[])[0]
    assert not LocalRouteSelector(ref,WideRoad(),replace(cfg,smooth_global_return_enabled=False)).validate(path,pose,[])[0]
    assert return_speed_limit(path,pose,110/3.6,cfg)==pytest.approx(math.sqrt(1.5/.18),abs=1e-5)
    assert core.validate(circular(.30),pose,[])[1]=='STEERING_LIMIT'


def test_fast_entry_waits_for_braking_instead_of_admitting_tight_curve(monkeypatch):
    cfg=InspectionConfig(smooth_global_return_enabled=True);ref=np.c_[np.arange(0.,40.,.25),np.zeros(160)]
    core=LocalRouteSelector(ref,WideRoad(),cfg);pose=np.array([0.,0.,0.,15.]);path=circular(.18)
    monkeypatch.setattr(core.smooth_return_job,'poll',lambda *a,**k:[path])
    accepted,audit=core.smooth_rejoin(pose,[],0.,35.,0.)
    assert accepted is None and 'PREPARE_RETURN_SPEED'in audit['failures']
    assert audit['prepare_speed_mps']<3.


@pytest.mark.parametrize('delay',[0,2])
def test_recorded_return_rejoins_global_before_old_window_runs_out(delay):
    from morai_navigation.follower_core import Follower
    from morai_navigation.lattice_core import vehicle_samples,wrap
    from morai_common.collision import collides
    core,ego,objects=recorded();steer=0.;history=[ego.copy()]*(delay+1);actuators=[steer]*(delay+1)
    follower=None;out=None;rejoined=False
    for k in range(700):
        history.append(ego.copy());observed=history[-delay-1]
        if k%4==0:
            _,out=update(core,observed,objects,k*.05,k+1)
            assert out['path']is not None,(ego,out)
            p=out['path'];follower=Follower(np.c_[p['xy'],np.zeros((len(p['xy']),2))],60.,sign=1.,
                terminal=out['terminal'],curvature_lookahead=True,minimum_lookahead=1.5,
                turn_preview_angle=.35,steering_rate_per_second=2.,lookahead_time_s=.55,
                minimum_lookahead_time_s=.6,maximum_lookahead_m=22.,control_prediction_s=.1)
            follower.steer=steer
        _,steer,stop=follower.command(observed,0,.05,1000.+k*.05)
        assert not stop,follower.reason
        actuators.append(steer);actual=actuators[-delay-1]
        ego[3]+=float(np.clip(out['speed_mps']-ego[3],-.1,.1));ds=ego[3]*.05
        curvature=math.tan(actual*math.radians(36.25))/2.7;mid=ego[2]+curvature*ds/2
        ego[:2]+=ds*np.array([math.cos(mid),math.sin(mid)]);ego[2]+=curvature*ds
        assert core.road.contains(vehicle_samples(ego[None,:2],ego[None,2],core.cfg,0.),ego[None,2])
        assert not collides(ego[None,:2],ego[None,2],objects,core.cfg)
        _,lat,heading,_=projection(core.reference,ego)
        if abs(lat)<.25 and abs(float(wrap(ego[2]-heading)))<math.radians(8.)and out['state']=='FOLLOW_GLOBAL':
            rejoined=True;break
    assert rejoined,(ego,out)


def test_final_executor_understands_return_policy_and_recomputes_its_speed(tmp_path):
    import rclpy,copy
    from rclpy.time import Time
    from types import SimpleNamespace
    from geometry_msgs.msg import PoseStamped
    from vehicle_state_interface_msgs.msg import LocalPlan
    from morai_navigation.local_path_executor import LocalPathExecutor
    class Capture:
        def publish(self,m):self.msg=m
    s=np.arange(-5.,18.01,.05);k=.18;r=1/k;xy=np.c_[r*np.sin(s/r),r*(1-np.cos(s/r))]
    (tmp_path/'link_set.json').write_text(json.dumps([dict(idx='a',points=np.c_[xy,np.zeros(len(xy))].tolist(),width_start=5.,width_end=5.)]))
    rclpy.init(args=['--ros-args','-p','map_path:='+str(tmp_path),'-p','smooth_global_return_enabled:=true','-p','max_speed_kmh:=60.0'])
    n=LocalPathExecutor();n.output=Capture();n.path_pub=Capture();n.status_pub=Capture();n.get_clock=lambda:SimpleNamespace(now=lambda:Time(seconds=1000.))
    try:
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=Time(seconds=1000.).to_msg();state.status=state.VALID;state.map_id=1;state.pose.orientation.w=1.;n.on_state(state)
        route=RoutePlan();route.header=state.header;route.map_id=1;route.link_ids=['a']
        for point in xy:
            p=PoseStamped();p.header=route.header;p.pose.position.x=float(point[0]);p.pose.position.y=float(point[1]);p.pose.orientation.w=1.;route.poses.append(p)
        n.on_route(route);objects=TrackedObstacles();objects.header=state.header;objects.map_id=1;objects.valid=True;n.on_objects(objects)
        plan=LocalPlan();plan.header=state.header;plan.route_header=route.header;plan.obstacle_stamp=objects.header.stamp;plan.map_id=1;plan.valid=True;plan.blocked=False;plan.status='RETURN_GLOBAL_SMOOTH';plan.target_speed_mps=60/3.6
        ss=np.arange(0.,12.01,.05)
        for a in ss:
            p=PoseStamped();p.header=plan.header;p.pose.position.x=float(r*math.sin(a/r));p.pose.position.y=float(r*(1-math.cos(a/r)));p.pose.orientation.z=math.sin(k*a/2);p.pose.orientation.w=math.cos(k*a/2);plan.poses.append(p)
        n.on_candidate(plan);n.tick()
        assert n.output.msg.valid and not n.output.msg.blocked,json.loads(n.status_pub.msg.data)
        assert n.output.msg.status=='RETURN_GLOBAL_SMOOTH'
        assert 0.<n.output.msg.target_speed_mps<=math.sqrt(1.5/.18)+1e-5
        n.cfg.smooth_global_return_enabled=False;n.tick()
        assert n.output.msg.blocked and 'STEERING_LIMIT'in n.output.msg.status
    finally:n.destroy_node();rclpy.shutdown()


def test_extension_is_requested_while_valid_prefix_remains_and_pins_its_geometry():
    cfg=InspectionConfig(smooth_global_return_enabled=True,maximum_horizon_m=100.)
    ref=np.c_[np.arange(0.,200.01,.25),np.zeros(801)];pose=np.array([0.,3.5,0.,0.])
    core=LocalRouteSelector(ref,WideRoad(),cfg)
    full,_=core.smooth_rejoin(pose,[],0.,35.,0.);assert full is not None
    arc,_=curvature_samples(full['xy'],full['yaw']);end=int(np.searchsorted(arc,10.))
    old=dict(full,xy=full['xy'][:end].copy(),yaw=full['yaw'][:end].copy(),window_limited=True,terminal=False,
        end_station=float(full['xy'][end-1,0]))
    core.active=old;core.smooth_return_pending=old;core.smooth_return_job.retry_at=-float('inf')
    extended,audit=core.smooth_rejoin(pose,[],0.,35.,.2)
    assert extended is not None and extended['end_station']>old['end_station']+5.,audit
    anchor=int(np.searchsorted(arc[:end],5.))
    np.testing.assert_array_equal(extended['xy'][:anchor],old['xy'][:anchor])


def test_pending_async_geometry_does_not_revoke_existing_valid_path():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from morai_navigation.smooth_return import SmoothReturnJob
    core,pose,objects=recorded();_,out=update(core,pose,objects)
    old=out['path'];core.active=old;core.smooth_return_pending=None
    entered=threading.Event();release=threading.Event()
    with ThreadPoolExecutor(max_workers=1)as pool:
        blocker=pool.submit(lambda:(entered.set(),release.wait(3.)));assert entered.wait(1.)
        core.smooth_return_job=SmoothReturnJob(pool)
        try:
            _,pending=update(core,pose,objects,.2,2)
            assert pending['path']is not None
            np.testing.assert_array_equal(pending['path']['xy'],old['xy'])
            assert core.smooth_return_job.future is not None
        finally:release.set();blocker.result(timeout=3.)
        core.smooth_return_job.future.result(timeout=3.)
        _,ready=update(core,pose,objects,.4,3)
        assert ready['path']['smooth_return']and core.validate(ready['path'],pose,objects)[0]


def test_alignment_does_not_drop_valid_world_curve_before_a_later_global_kink():
    cfg=InspectionConfig(smooth_global_return_enabled=True,maximum_horizon_m=100.)
    x=np.arange(0.,100.01,.25);y=np.zeros(len(x));y[np.argmin(abs(x-50.))]=.2
    ref=np.c_[x,y];core=LocalRouteSelector(ref,WideRoad(),cfg,fixed_cruise_speed=True,
        prioritize_global_return=True,immediate_safe_return_enabled=True)
    pose=np.array([20.,0.,0.,0.]);s=np.arange(20.,45.01,.25)
    fixed=dict(xy=np.c_[s,np.zeros(len(s))],yaw=np.zeros(len(s)),offset=0.,end_station=45.,
        smooth_return=True,world_rejoin=True,swept_rejoin=True,transition_m=16.,rejoin_end_station=35.,terminal=False)
    core.active=fixed;core.smooth_return_pending=fixed;core.mode='RETURN_GLOBAL'
    result,out=update(core,pose,[])
    assert result['global_path_safety']['reason']=='STEERING_LIMIT'
    assert out['path']is not None and out['path']['smooth_return'],out
    assert out['state']=='RETURN_GLOBAL'and core.smooth_return_pending is not None


def test_priority_return_lock_accepts_pinned_smooth_replacement():
    core,pose,objects=recorded();_,initial=update(core,pose,objects)
    old=dict(initial['path'],priority_return=True)
    old.pop('smooth_return');core.active=old;core.smooth_return_pending=None
    core.pass_station=projection(core.reference,pose)[0]-1.;core.mode='RETURN_GLOBAL'
    result,out=update(core,pose,objects,1.,2)
    assert result['smooth_global_return']['valid'],result.get('smooth_global_return')
    assert out['path']['smooth_return']and out['state']=='RETURN_GLOBAL',out
    arc,_=curvature_samples(old['xy'],old['yaw']);anchor=int(np.searchsorted(arc,5.))
    np.testing.assert_array_equal(out['path']['xy'][:anchor],old['xy'][:anchor])
