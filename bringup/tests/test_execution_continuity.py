"""Search outcomes may retain geometry only after newer evidence is checked."""
import copy,json
import numpy as np
import pytest
from geometry_msgs.msg import Point,Vector3
from rclpy.time import Time
from vehicle_state_interface_msgs.msg import TrackedObstacle
from test_local_path_executor import executor


def search_failure(n,reason='ALL_CANDIDATES_OBSTRUCTED',stamp=None):
    failure=copy.deepcopy(n.candidate)
    failure.valid=False;failure.blocked=True;failure.status='FINISHED' if reason=='FINISHED' else 'BLOCKED: '+reason
    failure.obstacle_stamp=stamp or n.objects.header.stamp
    n.on_candidate(failure)
    return failure


def obstacle(n,x=10.,y=0.,vy=0.):
    obj=TrackedObstacle();obj.id=1;obj.pose.position=Point(x=x,y=y,z=1.)
    obj.pose.orientation.w=1.;obj.size=Vector3(x=2.,y=1.,z=2.)
    obj.last_observed_stamp=n.objects.header.stamp
    obj.occupied_footprint=[Point(x=x+dx,y=y+dy) for dx,dy in [(-1.,-.5),(1.,-.5),(1.,.5),(-1.,.5)]]
    obj.motion_verified=bool(vy);obj.velocity.y=vy
    n.objects.objects=[obj]


@pytest.mark.parametrize('reason',['ALL_CANDIDATES_OBSTRUCTED',
    'NO_EXECUTABLE_PATH: OUTSIDE_MAPPED_ROAD,STEERING_LIMIT',
    'NO_EXECUTABLE_PATH: FULL_BODY_COLLISION'])
def test_failed_grid_search_preserves_independently_safe_world_curve(executor,reason):
    n=executor;source=n.candidate;search_failure(n,reason);n.tick()
    assert n.candidate is source and n.output.msg.valid and not n.output.msg.blocked
    assert n.output.msg.obstacle_stamp==n.objects.header.stamp
    status=json.loads(n.status_pub.msg.data)
    assert status['retained_while_replanning'] and status['reason']=='FRESH_PATH_VALIDATED'


def test_rejected_scan_must_reach_executor_before_any_retention(executor):
    n=executor
    old=Time(nanoseconds=n.get_clock().now().nanoseconds-100_000_000).to_msg()
    n.objects.header.stamp=old
    rejected=n.get_clock().now().to_msg();search_failure(n,stamp=rejected);n.tick()
    assert n.output.msg.blocked and 'WAIT_REJECTED_SEARCH_OCCUPANCY' in n.output.msg.status
    n.objects.header.stamp=rejected;n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked


def test_delayed_failure_and_candidate_cannot_roll_evidence_barrier_back(executor):
    n=executor;older=copy.deepcopy(n.objects.header.stamp)
    newer=n.get_clock().now().to_msg();search_failure(n,stamp=newer)
    search_failure(n,stamp=older)
    candidate=copy.deepcopy(n.candidate);candidate.obstacle_stamp=newer;n.on_candidate(candidate)
    n.objects.header.stamp=older;n.tick()
    assert n.output.msg.blocked and 'WAIT_REJECTED_SEARCH_OCCUPANCY' in n.output.msg.status


@pytest.mark.parametrize('fault',['body','motion','road','curvature','entry','sensor','state','timeout'])
def test_retention_never_bypasses_current_safety_checks(executor,fault):
    n=executor;search_failure(n)
    if fault=='body':obstacle(n)
    if fault=='motion':obstacle(n,x=10.,y=7.,vy=-2.)
    if fault=='road':
        xy,yaw=n.geometry;xy=xy.copy();xy[:,1]=3.5;n.geometry=(xy,yaw);n.state.pose.position.y=3.5
    if fault=='curvature':
        xy,yaw=n.geometry;n.geometry=(xy,np.linspace(0.,10.,len(yaw)))
    if fault=='entry':n.state.pose.position.y=.7
    if fault=='sensor':n.objects.header.stamp.sec-=2
    if fault=='state':n.state.header.stamp.sec-=2
    if fault=='timeout':n.candidate.header.stamp.sec-=2
    n.tick()
    assert n.output.msg.blocked and not n.output.msg.valid and not n.output.msg.poses
    if fault=='motion':assert 'FULL_BODY_COLLISION' in n.output.msg.status
    if fault=='timeout':assert 'PLANNING_CANDIDATE_STALE' in n.output.msg.status


@pytest.mark.parametrize('reason',['STOP','USER_STOP','FINISHED','REPOSITIONED: request a new destination',
    'INVALID_GLOBAL_ROUTE','ALL_CANDIDATES_OBSTRUCTED: unknown',
    'NO_EXECUTABLE_PATH: ','NO_EXECUTABLE_PATH: STEERING_LIMIT,UNKNOWN'])
def test_explicit_and_unknown_stop_reasons_cancel_held_geometry(executor,reason):
    n=executor;search_failure(n,reason);n.tick()
    assert n.candidate is None and n.output.msg.blocked
    if reason=='FINISHED':assert n.output.msg.status=='FINISHED'


def test_search_failure_without_obstacle_evidence_cannot_retain(executor):
    n=executor;search_failure(n,stamp=Time(nanoseconds=0).to_msg());n.tick()
    assert n.candidate is None and n.output.msg.blocked


def test_route_replacement_clears_candidate_and_retention_barrier(executor):
    n=executor;old=n.candidate;search_failure(n)
    route=copy.deepcopy(n.route);route.header.stamp.nanosec+=1;n.on_route(route);n.on_candidate(old);n.tick()
    assert n.candidate is None and n.rejected_obstacle_stamp is None and n.output.msg.blocked
