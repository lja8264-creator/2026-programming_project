"""Finite avoidance refills, proposal expiry races and tracking room."""
import copy,json,math
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import pytest
from rclpy.time import Time
from test_local_path_executor import executor
from test_execution_continuity import obstacle as executor_obstacle
from test_local_route_follow import Road,obstacle
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.turn_connector import TurnSettings


def update(core,pose,objects,k):
    report=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    return report,core.update(report,pose,objects,1.+k*.1,k+1)


@pytest.mark.parametrize('enabled',[False,True])
def test_distant_tail_obstruction_refills_before_original_window_runs_out(enabled):
    reference=np.c_[np.arange(0.,200.,.25),np.zeros(800)]
    cfg=InspectionConfig(avoidance_continuity_enabled=enabled,avoidance_road_margin_m=.3)
    with ThreadPoolExecutor(max_workers=1)as pool:
        core=LocalRouteSelector(reference,Road(),cfg,smooth_avoidance_enabled=True,
            turn_executor=pool,turn_settings=TurnSettings(enabled=False))
        objects=[obstacle()];pose=np.array([0.,0.,0.,3.])
        _,initial=update(core,pose,objects,0);old=initial['path']
        pose=np.r_[old['xy'][65],old['yaw'][65],3.]
        objects.append(dict(id=2,center=np.array([42.,old['offset']+.8,1.]),size=np.array([2.,1.,1.]),yaw=0.))
        accepted=False
        for k in range(15):
            report,out=update(core,pose,objects,k+1)
            assert out['path']is not None and core.validate(out['path'],pose,objects)[0]
            if report.get('avoidance_continuation',{}).get('accepted'):
                assert out['path']['end_station']>old['end_station']+10.
                assert out['speed_mps']>0. and out['state']=='FOLLOW_LOCAL'
                accepted=True;break
            assert out['path']['end_station']==old['end_station']
        assert accepted==enabled


@pytest.mark.parametrize('fault',[None,'obstacle','sensor','state'])
def test_unaccepted_proposal_expiring_before_first_tick_rechecks_last_curve(executor,fault):
    n=executor;n.retain_validated_geometry=True;n.tick();assert n.output.msg.valid
    old=n.candidate;original_stamp=copy.deepcopy(old.header.stamp)
    proposed=copy.deepcopy(old);proposed.header.stamp.nanosec+=1
    n.on_candidate(proposed);assert n.validated_candidate is None
    future=Time(nanoseconds=n.get_clock().now().nanoseconds+1_100_000_000)
    n.get_clock=lambda:SimpleNamespace(now=lambda:future)
    n.state.header.stamp=future.to_msg();n.objects.header.stamp=future.to_msg()
    if fault=='obstacle':executor_obstacle(n)
    if fault=='sensor':n.objects.header.stamp.sec-=2
    if fault=='state':n.state.header.stamp.sec-=2
    n.tick()
    if fault is None:
        assert n.output.msg.valid and not n.output.msg.blocked,json.loads(n.status_pub.msg.data)
        assert n.candidate is old and n.candidate.header.stamp==original_stamp
        status=json.loads(n.status_pub.msg.data)
        assert status['retained_while_replanning']and status['discarded_pending_candidate_age_s']>1.
    else:
        assert n.output.msg.blocked and not n.output.msg.valid
        assert 'PLANNING_CANDIDATE_STALE'not in n.output.msg.status


def straight(y,length=30.):
    x=np.arange(0.,length+.01,.25)
    return dict(xy=np.c_[x,np.full(len(x),y)],yaw=np.zeros(len(x)),offset=y,global_follow=False)


def test_avoidance_requires_future_road_tracking_room_and_physical_body_still_stops():
    reference=np.c_[np.arange(0.,100.,.25),np.zeros(400)]
    cfg=InspectionConfig(avoidance_road_margin_m=.3)
    core=LocalRouteSelector(reference,Road(),cfg)
    edge=straight(5.8);pose=np.array([0.,5.8,0.,0.])
    legacy=LocalRouteSelector(reference,Road(),replace(cfg,avoidance_road_margin_m=0.))
    assert legacy.validate(edge,pose,[])[0]
    assert core.validate(edge,pose,[])==(False,'AVOIDANCE_ROAD_TRACKING_MARGIN')
    assert core.validate(straight(5.5),np.array([0.,5.5,0.,0.]),[])[0]
    assert core.validate(straight(5.5),np.array([0.,6.1,0.,0.]),[],tracking_entry_limits=(1.,.4))==(False,'CURRENT_BODY_OUTSIDE_ROAD')


def test_road_tracking_margin_search_failure_keeps_only_freshly_safe_geometry(executor):
    n=executor;n.tick();assert n.output.msg.valid
    failure=copy.deepcopy(n.candidate);failure.valid=False;failure.blocked=True
    failure.status='BLOCKED: NO_EXECUTABLE_PATH: AVOIDANCE_ROAD_TRACKING_MARGIN'
    n.on_candidate(failure);n.tick()
    assert n.output.msg.valid and json.loads(n.status_pub.msg.data)['retained_while_replanning']
    executor_obstacle(n);n.tick();assert n.output.msg.blocked


def test_expired_proposal_observation_barrier_cannot_be_skipped(executor):
    n=executor;n.retain_validated_geometry=True;n.tick();old=n.candidate
    base=n.get_clock().now().nanoseconds;proposed=copy.deepcopy(old)
    proposed.obstacle_stamp=Time(nanoseconds=base+1_000_000_000).to_msg();n.on_candidate(proposed)
    future=Time(nanoseconds=base+1_100_000_000);n.get_clock=lambda:SimpleNamespace(now=lambda:future)
    n.state.header.stamp=future.to_msg();n.objects.header.stamp=Time(nanoseconds=base+900_000_000).to_msg()
    n.tick();assert n.output.msg.blocked and 'WAIT_REJECTED_SEARCH_OCCUPANCY'in n.output.msg.status
    n.objects.header.stamp=proposed.obstacle_stamp;n.tick();assert n.output.msg.valid


def test_road_buffer_does_not_reclassify_a_return_or_merge_as_ordinary_avoidance():
    reference=np.c_[np.arange(0.,100.,.25),np.zeros(400)]
    core=LocalRouteSelector(reference,Road(),InspectionConfig(avoidance_road_margin_m=.3))
    edge=straight(5.8);pose=np.array([0.,5.8,0.,0.])
    assert core.validate(dict(edge,offset=0.),pose,[])[0]
    assert core.validate(dict(edge,offset=0.,ordinary_avoidance=True),pose,[])[1]=='AVOIDANCE_ROAD_TRACKING_MARGIN'
    assert core.validate(dict(edge,offset=0.,ordinary_avoidance=True,return_path=True),pose,[])[0]


@pytest.mark.parametrize('margin',[-.1,float('nan'),1.1])
def test_invalid_road_tracking_margin_rejected(margin):
    with pytest.raises(ValueError,match='avoidance road margin'):
        InspectionConfig(avoidance_road_margin_m=margin).validate()


@pytest.mark.parametrize('speed_cap',[5.,8.])
def test_two_obstacles_with_tracking_and_refill_return_without_window_stop(speed_cap):
    from morai_navigation.follower_core import Follower
    from morai_navigation.lattice_core import vehicle_samples
    from morai_common.collision import collides
    cfg=InspectionConfig(avoidance_continuity_enabled=True,avoidance_road_margin_m=.3,
        smooth_global_return_enabled=True,maximum_horizon_m=100.,horizon_time_s=8.)
    reference=np.c_[np.arange(0.,200.,.25),np.zeros(800)]
    objects=[obstacle(),dict(id=2,center=np.array([42.,-1.8,1.]),size=np.array([2.,1.,1.]),yaw=0.)]
    with ThreadPoolExecutor(max_workers=1)as pool:
        core=LocalRouteSelector(reference,Road(),cfg,smooth_avoidance_enabled=True,turn_executor=pool,
            turn_settings=TurnSettings(enabled=False),fixed_cruise_speed=True,prioritize_global_return=True,
            swept_rejoin_enabled=True,immediate_safe_return_enabled=True,continuous_return_enabled=True)
        ego=np.array([0.,0.,0.,3.]);steer=0.;refills=0
        for k in range(1000):
            if k%4==0:
                report=inspect_candidates(ego,objects,cfg,reference,reference_source='GLOBAL_PATH')
                out=core.update(report,ego,objects,k*.05,k+1)
                assert out['path']is not None,(ego,out)
                refills+=bool(report.get('avoidance_continuation',{}).get('accepted'))
                path=out['path']
                follower=Follower(np.c_[path['xy'],np.zeros((len(path['xy']),2))],60.,sign=1.,
                    terminal=out['terminal'],curvature_lookahead=True,minimum_lookahead=1.5,turn_preview_angle=.35,
                    steering_rate_per_second=2.,lookahead_time_s=.55,minimum_lookahead_time_s=.6,
                    maximum_lookahead_m=22.,control_prediction_s=.1)
                follower.steer=steer
            _,steer,stop=follower.command(ego,0,.05,1000.+k*.05)
            assert not stop,follower.reason
            ego[3]+=float(np.clip(min(out['speed_mps'],speed_cap)-ego[3],-.1,.1))
            ds=ego[3]*.05;curvature=math.tan(steer*math.radians(36.25))/2.7;mid=ego[2]+curvature*ds/2
            ego[:2]+=ds*np.array([math.cos(mid),math.sin(mid)]);ego[2]+=curvature*ds
            assert ego[3]>.2 and not collides(ego[None,:2],ego[None,2],objects,cfg)
            assert core.road.contains(vehicle_samples(ego[None,:2],ego[None,2],cfg,0.),ego[None,2])
            if ego[0]>75. and out['state']=='FOLLOW_GLOBAL':break
        assert ego[0]>75. and refills>0 and out['state']=='FOLLOW_GLOBAL'
