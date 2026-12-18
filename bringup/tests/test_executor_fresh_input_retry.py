"""Age crossing may use one newly arrived batch, never extend input lifetime."""
import copy,json,threading,time
import pytest,rclpy
from rclpy.time import Time
from rclpy.executors import MultiThreadedExecutor,SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,TrackedObstacles
from geometry_msgs.msg import Point,Vector3
from vehicle_state_interface_msgs.msg import TrackedObstacle
from test_local_path_executor import executor


class Clock:
    def __init__(self):self.ns=1_000_000_000_000
    def now(self):return Time(nanoseconds=self.ns)
    def advance(self,seconds):self.ns+=int(seconds*1e9)


def prepare(node,monkeypatch):
    clock=Clock();monkeypatch.setattr(node,'get_clock',lambda:clock)
    state=copy.deepcopy(node.state);state.header.stamp=Time(nanoseconds=clock.ns-290_000_000).to_msg();node.on_state(state)
    objects=copy.deepcopy(node.objects);objects.header.stamp=Time(nanoseconds=clock.ns-490_000_000).to_msg();node.on_objects(objects)
    source=copy.deepcopy(node.candidate);source.header.stamp=clock.now().to_msg();source.obstacle_stamp=objects.header.stamp;node.on_candidate(source)
    return clock,source


def observations(node,clock,fault=None):
    state=copy.deepcopy(node.state);state.header.stamp=clock.now().to_msg()
    objects=copy.deepcopy(node.objects);objects.header.stamp=clock.now().to_msg()
    if fault=='map':state.map_id+=1;objects.map_id+=1
    if fault=='collision':
        obj=TrackedObstacle();obj.id=7;obj.pose.position=Point(x=10.,z=1.);obj.pose.orientation.w=1.
        obj.size=Vector3(x=2.,y=1.,z=2.);obj.last_observed_stamp=objects.header.stamp
        obj.occupied_footprint=[Point(x=x,y=y) for x,y in [(9.,-.5),(11.,-.5),(11.,.5),(9.,.5)]];objects.objects=[obj]
    return state,objects


def during_validation(node,clock,callback):
    original=node.validator.validate;calls=[]
    def checked(*args,**kwargs):
        result=original(*args,**kwargs);calls.append(result)
        if len(calls)==1:clock.advance(.02);callback()
        return result
    node.validator.validate=checked
    return calls


def test_safe_new_batch_rechecks_same_candidate_without_timestamp_forgery(executor,monkeypatch):
    node=executor;clock,source=prepare(node,monkeypatch);origin=copy.deepcopy(source.header.stamp)
    def incoming():
        state,objects=observations(node,clock);node.queue_state(state);node.queue_objects(objects)
    calls=during_validation(node,clock,incoming);node.tick();status=json.loads(node.status_pub.msg.data)
    assert len(calls)==2 and node.output.msg.valid and not node.output.msg.blocked
    assert node.candidate is source and source.header.stamp==origin
    assert node.output.msg.obstacle_stamp==node.objects.header.stamp
    assert status['validation_attempts']==2 and status['checked_sensor_age_s']==0.
    assert status['input_refresh_retry']['previous_sensor_age_s']==pytest.approx(.51)
    assert node.count_publishers('/vehicle/control_cmd')==0


@pytest.mark.parametrize('fault',['none','only_state','only_objects','same_stamp','old_receive','future','collision','map'])
def test_missing_or_unsafe_new_input_never_uses_retry_as_permission(executor,monkeypatch,fault):
    node=executor;clock,_=prepare(node,monkeypatch)
    def incoming():
        if fault=='none':return
        state,objects=observations(node,clock,fault)
        if fault=='same_stamp':state.header.stamp=node.state.header.stamp;objects.header.stamp=node.objects.header.stamp
        if fault=='future':
            state.header.stamp=Time(nanoseconds=clock.ns+1_000_000_000).to_msg();objects.header.stamp=state.header.stamp
        received=time.monotonic()-1. if fault=='old_receive' else time.monotonic()
        if fault!='only_objects':node.input_mailbox.put('state',state,received)
        if fault!='only_state':node.input_mailbox.put('objects',objects,received)
    calls=during_validation(node,clock,incoming);node.tick()
    assert node.output.msg.blocked and not node.output.msg.valid
    if fault=='collision':assert len(calls)==2 and 'FULL_BODY_COLLISION' in node.output.msg.status
    if fault=='map':assert node.candidate is None and 'VEHICLE_MAP_CHANGED' in node.output.msg.status
    if fault=='none':assert 'INPUT_AGED_DURING_EXECUTION_RECHECK' in node.output.msg.status


def test_at_most_one_retry_even_when_more_fresh_data_arrives(executor,monkeypatch):
    node=executor;clock,_=prepare(node,monkeypatch);original=node.validator.validate;calls=[]
    def checked(*args,**kwargs):
        result=original(*args,**kwargs);calls.append(result);clock.advance(.02 if len(calls)==1 else .31)
        state,objects=observations(node,clock);node.queue_state(state);node.queue_objects(objects)
        return result
    node.validator.validate=checked;node.tick();status=json.loads(node.status_pub.msg.data)
    assert len(calls)==2 and node.output.msg.blocked and status['validation_attempts']==2
    assert 'INPUT_AGED_DURING_EXECUTION_RECHECK' in node.output.msg.status


def test_pending_entry_proposal_keeps_original_backup_and_evidence_barrier_on_retry(executor,monkeypatch):
    node=executor;clock,old=prepare(node,monkeypatch);node.retain_validated_geometry=True;node.tick()
    assert node.validated_candidate is old
    proposal=copy.deepcopy(old)
    for p in proposal.poses:p.pose.position.x+=1.
    node.on_candidate(proposal)
    def incoming():
        state,objects=observations(node,clock);node.queue_state(state);node.queue_objects(objects)
    calls=during_validation(node,clock,incoming);node.tick();status=json.loads(node.status_pub.msg.data)
    assert len(calls)==4 and node.output.msg.valid and not node.output.msg.blocked
    assert node.candidate is proposal and node.validated_candidate is old and node.last_validated[0] is old
    assert node.rejected_obstacle_stamp==pytest.approx(999.51)
    assert status['retained_pending_candidate'] and status['validation_attempts']==2


@pytest.mark.parametrize('threads',[1,2])
def test_real_ros_sensor_callbacks_can_queue_during_validation_only_with_parallel_executor(executor,monkeypatch,threads):
    node=executor;real_clock=node.get_clock()
    for timer in list(node.timers):timer.cancel()
    clock,source=prepare(node,monkeypatch)
    pubnode=Node('retry_sensor_source')
    statepub=pubnode.create_publisher(CmdAndPoseVel,'/vehicle/state',1)
    objectpub=pubnode.create_publisher(TrackedObstacles,'/safety/current_obstacles',QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
    pool=MultiThreadedExecutor(num_threads=2) if threads==2 else SingleThreadedExecutor()
    pool.add_node(node);pool.add_node(pubnode)
    output=threading.Event();requested=threading.Event();queued=threading.Event();stop=threading.Event()
    capture=node.status_pub
    def published(message):capture.msg=message;output.set()
    monkeypatch.setattr(capture,'publish',published)
    original=node.validator.validate;calls=[];queued_during_check=[]
    def checked(*args,**kwargs):
        result=original(*args,**kwargs);calls.append(result)
        if len(calls)==1:
            for timer in list(node.timers):timer.cancel()
            clock.advance(.02);requested.set();queued_during_check.append(queued.wait(.25))
        return result
    node.validator.validate=checked
    def publish():
        if not requested.wait(2.):return
        state,objects=observations(node,clock)
        until=time.monotonic()+.3
        while time.monotonic()<until and not stop.is_set():
            statepub.publish(state);objectpub.publish(objects)
            with node.input_mailbox.lock:both={'state','objects'}<=node.input_mailbox.latest.keys()
            if both:queued.set();return
            time.sleep(.005)
    spin=threading.Thread(target=pool.spin,daemon=True);writer=threading.Thread(target=publish,daemon=True)
    try:
        spin.start();until=time.monotonic()+2.
        while time.monotonic()<until and (statepub.get_subscription_count()==0 or objectpub.get_subscription_count()==0):time.sleep(.01)
        writer.start();node.create_timer(.02,node.tick,clock=real_clock)
        assert output.wait(3.)
        if threads==1:
            assert len(calls)==1 and node.output.msg.blocked and queued_during_check==[False]
            assert 'INPUT_AGED_DURING_EXECUTION_RECHECK' in node.output.msg.status
        else:
            assert len(calls)==2 and queued_during_check==[True] and node.output.msg.valid and not node.output.msg.blocked
            assert node.candidate is source and json.loads(capture.msg.data)['validation_attempts']==2
    finally:
        stop.set();requested.set();queued.set();pool.shutdown(timeout_sec=2.);spin.join(2.);writer.join(2.);pubnode.destroy_node()
