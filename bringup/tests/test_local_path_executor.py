"""Slow planning must not pulse a safely revalidated control path off/on."""
import copy,json
import pytest,rclpy
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped,Point,Vector3
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,LocalPlan,TrackedObstacles,TrackedObstacle
from morai_navigation.local_path_executor import LocalPathExecutor

class Capture:
    def publish(self,msg):self.msg=msg

@pytest.fixture
def executor(tmp_path):
    (tmp_path/'link_set.json').write_text(json.dumps([dict(idx='a',points=[[-20.,0.,0.],[200.,0.,0.]],width_start=3.5,width_end=3.5)]))
    rclpy.init(args=['--ros-args','-p',f'map_path:={tmp_path}']);n=LocalPathExecutor()
    n.output=Capture();n.path_pub=Capture();n.status_pub=Capture()
    state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=n.get_clock().now().to_msg()
    state.status=CmdAndPoseVel.VALID;state.map_id=1;state.pose.orientation.w=1.;n.on_state(state)
    route=RoutePlan();route.header=copy.deepcopy(state.header);route.map_id=1;route.link_ids=['a']
    for i in range(401):
        p=PoseStamped();p.header=copy.deepcopy(route.header);p.pose.position.x=i*.25;p.pose.orientation.w=1.;route.poses.append(p)
    n.on_route(route)
    objects=TrackedObstacles();objects.header=copy.deepcopy(state.header);objects.map_id=1;objects.valid=True;n.on_objects(objects)
    candidate=LocalPlan();candidate.header=copy.deepcopy(state.header);candidate.route_header=copy.deepcopy(route.header)
    candidate.obstacle_stamp=objects.header.stamp;candidate.map_id=1;candidate.valid=True;candidate.blocked=False
    candidate.poses=copy.deepcopy(route.poses[:141]);candidate.target_speed_mps=3.;candidate.status='FOLLOW_GLOBAL';n.on_candidate(candidate)
    yield n
    n.destroy_node();rclpy.shutdown()


def test_slow_search_does_not_stop_a_path_checked_against_latest_sensors(executor):
    n=executor;n.tick();assert n.output.msg.valid and not n.output.msg.blocked
    source=n.candidate;source.header.stamp=Time(nanoseconds=n.get_clock().now().nanoseconds-int(.65*1e9)).to_msg()
    failure=copy.deepcopy(source);failure.header.stamp=n.get_clock().now().to_msg();failure.valid=False;failure.blocked=True
    failure.status='BLOCKED: INPUT_AGED_DURING_EXECUTION_CHECK';n.on_candidate(failure)
    newest=copy.deepcopy(n.objects);newest.header.stamp=n.get_clock().now().to_msg();n.on_objects(newest);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked
    assert n.output.msg.obstacle_stamp==newest.header.stamp
    assert n.candidate is source  # Geometry origin time was not forged.
    assert json.loads(n.status_pub.msg.data)['retained_while_replanning']
    assert n.count_publishers('/vehicle/control_cmd')==0


def test_new_obstacle_blocks_previously_safe_path_during_slow_replan(executor):
    n=executor;n.tick();assert n.output.msg.valid
    o=TrackedObstacle();o.id=1;o.pose.position=Point(x=10.,z=1.);o.pose.orientation.w=1.;o.size=Vector3(x=4.,y=1.8,z=2.)
    o.last_observed_stamp=n.objects.header.stamp;o.occupied_footprint=[Point(x=x,y=y) for x,y in [(8.,-.9),(12.,-.9),(12.,.9),(8.,.9)]]
    n.objects.objects=[o];n.tick()
    assert n.output.msg.blocked and not n.output.msg.valid
    assert 'FULL_BODY_COLLISION' in n.output.msg.status


@pytest.mark.parametrize('fault',['sensor','state','planner','road','heading','speed'])
def test_real_invalid_inputs_and_geometry_still_stop(executor,fault):
    n=executor
    if fault=='sensor':n.objects.header.stamp.sec-=2
    if fault=='state':n.state.header.stamp.sec-=2
    if fault=='planner':n.candidate.header.stamp.sec-=2
    if fault=='road':
        for p in n.candidate.poses:p.pose.position.y=3.5
        n.state.pose.position.y=3.5
        n.on_candidate(n.candidate)
    if fault=='heading':
        m=copy.deepcopy(n.candidate);m.poses[0].pose.orientation.w=0.;n.on_candidate(m)
    if fault=='speed':n.candidate.target_speed_mps=float('nan')
    n.tick();assert n.output.msg.blocked and not n.output.msg.valid
    assert not n.output.msg.poses


def test_explicit_planner_block_cancels_old_safe_path(executor):
    n=executor;m=copy.deepcopy(n.candidate);m.blocked=True;m.status='BLOCKED: STOP'
    n.on_candidate(m);n.tick();assert n.output.msg.blocked
    assert n.candidate is None and 'STOP' in n.output.msg.status


def test_changed_mission_cannot_use_an_old_local_path(executor):
    n=executor;old=n.candidate;new=copy.deepcopy(n.route);new.header.stamp.nanosec+=1
    n.on_route(new);n.on_candidate(old);n.tick()
    assert n.output.msg.blocked and n.candidate is None


def test_finish_is_forwarded_as_finish_not_an_obstacle_wait(executor):
    n=executor;n.state.pose.position.x=n.route.poses[-1].pose.position.x;m=copy.deepcopy(n.candidate);m.blocked=True;m.terminal=True;m.status='FINISHED';n.on_candidate(m);n.tick()
    assert n.output.msg.status=='FINISHED' and n.output.msg.terminal and n.output.msg.blocked


@pytest.mark.parametrize('reason',[
    'INPUT_AGED_DURING_EXECUTION_RECHECK',
    'Canonical obstacle input invalid: Canonical obstacle input stale',
    'Canonical obstacle input invalid: Raw obstacle input invalid: DESKEW_POSE_GAP',
    'Raw obstacle input invalid: STALE_AFTER_PROCESSING',
])
def test_wrapped_timing_failure_keeps_geometry_but_never_stale_permission(executor,reason):
    n=executor;n.tick();assert n.output.msg.valid
    candidate=n.candidate
    failure=copy.deepcopy(candidate);failure.valid=False;failure.blocked=True
    failure.status='BLOCKED: '+reason;n.on_candidate(failure)
    assert n.candidate is candidate and n.hard_stop is None
    n.objects.header.stamp.sec-=2;n.tick()
    assert n.output.msg.blocked and not n.output.msg.valid
    objects=copy.deepcopy(n.objects);objects.header.stamp=n.get_clock().now().to_msg();n.on_objects(objects)
    state=copy.deepcopy(n.state);state.header.stamp=n.get_clock().now().to_msg();n.on_state(state)
    n.tick();assert n.output.msg.valid and not n.output.msg.blocked
    assert n.output.msg.obstacle_stamp==objects.header.stamp


@pytest.mark.parametrize('reason',['FULL_BODY_COLLISION','STOP','FINISHED',
    'Canonical obstacle input invalid: Raw obstacle input invalid: INVALID_CLOUD'])
def test_non_timing_failure_still_revokes_geometry(executor,reason):
    n=executor;n.tick();failure=copy.deepcopy(n.candidate)
    failure.valid=False;failure.blocked=True;failure.status='BLOCKED: '+reason
    n.on_candidate(failure);assert n.candidate is None
    n.tick();assert n.output.msg.blocked and not n.output.msg.valid


def test_startup_sensor_wait_does_not_mask_current_search_or_block_recovery(executor):
    n=executor;n.candidate_handoff_enabled=True;ready=copy.deepcopy(n.candidate)
    n.clear_candidate('BLOCKED: Canonical obstacle input invalid: WAIT LIDAR')
    failure=copy.deepcopy(ready);failure.header.stamp=n.get_clock().now().to_msg()
    failure.valid=False;failure.blocked=True
    failure.status='BLOCKED: DISTANCE_CANDIDATES_UNAVAILABLE: 2,4,1,5,0,6'
    n.on_candidate(failure);n.tick()
    assert n.hard_stop==failure.status and n.output.msg.blocked
    assert 'DISTANCE_CANDIDATES_UNAVAILABLE' in n.output.msg.status
    assert 'WAIT LIDAR' not in n.output.msg.status
    ready.header.stamp=n.get_clock().now().to_msg();n.on_candidate(ready);n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked and n.hard_stop is None

def test_short_window_marked_terminal_does_not_end_the_mission(executor):
    n = executor
    proposal = copy.deepcopy(n.candidate)
    proposal.poses = proposal.poses[:13]
    proposal.terminal = True
    n.global_follow_extension = True
    n.on_candidate(proposal)
    n.tick()
    assert n.output.msg.valid and not n.output.msg.terminal
    assert n.output.msg.poses[-1].pose.position.x >= 10.

    finish = copy.deepcopy(proposal)
    finish.poses = []
    finish.status = 'FINISHED'
    finish.blocked = True
    n.on_candidate(finish)
    n.tick()
    assert n.output.msg.valid and not n.output.msg.blocked
    assert n.output.msg.status != 'FINISHED'

def test_braking_sweep_selects_heading_compatible_segment_at_corner():
    import math
    from morai_common.safety import path_sweep

    path = [[-4., 0.], [0., 0.], [0., 5.]]
    sweep = path_sweep([-.45, .10, math.pi / 2., 3.], path, 2.)
    assert sweep is not None
    xy, yaw, _ = sweep
    assert xy[-1, 1] > 1.9
    assert yaw[-1] > 1.4
