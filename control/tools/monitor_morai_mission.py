#!/usr/bin/env python3
"""Record an explicitly authorized MORAI mission; never silently reset a latch.

Read-only by default. --resume performs one stopped/fresh/clear safety reset and
one start request. --restore-goal republishes the user's saved destination after
a stack restart. Data is written under verification, including first stop input.
"""
import argparse,json,math,os,time
from pathlib import Path
import rclpy
from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
from rosidl_runtime_py.convert import message_to_ordereddict
from std_msgs.msg import String
from std_srvs.srv import Trigger
from geometry_msgs.msg import PoseStamped
from diagnostic_msgs.msg import DiagnosticArray
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,TrackedObstacles,LidarObstacles,LocalPlan,RoutePlan,VehicleControl


def resume_action(controller,safety,speed,controller_age,*,state_age=0.,safety_age=0.):
    # auto_start can already have accelerated before --resume's readiness check.
    # Waiting for that running vehicle to become stationary would stop the test
    # itself at the startup deadline, despite a healthy controller and path.
    if (controller.get('active') and controller.get('started')
            and 0<=controller_age<.5 and 0<=state_age<.15):return 'ALREADY_ACTIVE'
    if (safety and safety.get('input_valid') and not safety.get('emergency')
            and 0<=controller_age<.5 and 0<=state_age<.15 and 0<=safety_age<.3
            and math.isfinite(speed) and abs(speed)<.1):return 'START'
    return 'WAIT'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');ap.add_argument('--restore-goal',action='store_true')
    ap.add_argument('--seconds',type=float,default=180.);ap.add_argument('--name',default='mission_audit')
    ap.add_argument('--goal',nargs=3,type=float,help='Explicit simulation test destination x y yaw; requires --restore-goal')
    ap.add_argument('--record-inputs',action='store_true',help='Save full source-stamped planner/guardian inputs for corner replay')
    args=ap.parse_args()
    # Importing resume_action in unit tests must never change their isolated
    # DDS domain or expose synthetic inputs to the running simulator stack.
    os.environ.setdefault('ROS_DOMAIN_ID','13')
    os.environ.setdefault('ROS_AUTOMATIC_DISCOVERY_RANGE','LOCALHOST')
    root=Path(__file__).resolve().parents[1];out=root/'verification';out.mkdir(exist_ok=True)
    saved=json.loads((Path.home()/'.ros/morai_navigation/last_plan.json').read_text())
    (out/(args.name+'_original_route.json')).write_text(json.dumps(saved,indent=2))
    rclpy.init();n=rclpy.create_node('mission_evidence_recorder');data={};received={};started=time.monotonic()
    latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    latest=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
    def rx(key,msg):
        data[key]=msg;received[key]=time.monotonic()
        if inputs is not None and key in ('state','objects','raw','lidar_diag','candidate','decision','selection','safety','control','occupancy_timing'):
            if key=='raw':
                # Timing diagnosis needs receipt/source times, not duplicate
                # point arrays. Keep the recorder from adding heavy conversion
                # work to the simulated drive being measured.
                value=dict(header=dict(stamp=dict(sec=msg.header.stamp.sec,nanosec=msg.header.stamp.nanosec),
                    frame_id=msg.header.frame_id),valid=msg.valid,status=msg.status,object_count=len(msg.objects))
            else:value=json.loads(msg.data) if isinstance(msg,String) else message_to_ordereddict(msg)
            inputs.write(json.dumps(dict(key=key,received_wall=time.time(),received_monotonic=received[key],data=value))+'\n')
        if key in ('plan','candidate'):
            if msg.valid and not msg.blocked:data['last_valid_'+key]=msg
            # Preserve pre-stop geometry as well as a later empty stop result.
            # Compact SI triples keep every received execution path replayable.
            poses=[]
            for p in msg.poses:
                q=p.pose.orientation
                poses.append([p.pose.position.x,p.pose.position.y,
                    math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))])
            paths.write(json.dumps(dict(kind=key,elapsed_s=time.monotonic()-started,wall=time.time(),
                stamp=[msg.header.stamp.sec,msg.header.stamp.nanosec],frame=msg.header.frame_id,map_id=msg.map_id,
                valid=msg.valid,blocked=msg.blocked,status=msg.status,target_speed_mps=msg.target_speed_mps,poses=poses))+'\n')
        elif key=='lookahead':
            p=msg.pose.position
            paths.write(json.dumps(dict(kind=key,elapsed_s=time.monotonic()-started,wall=time.time(),
                stamp=[msg.header.stamp.sec,msg.header.stamp.nanosec],frame=msg.header.frame_id,xy=[p.x,p.y]))+'\n')
    for key,topic,kind,qos in [
        ('state','/vehicle/state',CmdAndPoseVel,latest),('raw','/perception/lidar_obstacles',LidarObstacles,latest),
        ('lidar_diag','/lidar/status',DiagnosticArray,latest),
        ('objects','/safety/current_obstacles',TrackedObstacles,latest),('route','/planning/route',RoutePlan,latch),
        ('plan','/planning/local_plan',LocalPlan,latest),('control','/vehicle/control_cmd',VehicleControl,latest),
        ('safe_control','/safety/safe_control_cmd',VehicleControl,latest),
        ('candidate','/planning/local_plan_candidate',LocalPlan,latest),('lookahead','/planning/lookahead',PoseStamped,latest),
        ('selection','/planning/selection_status',String,latest),
        ('occupancy_timing','/safety/occupancy_timing',String,latest),
        ('decision','/planning/decision_status',String,latch),('execution','/planning/execution_status',String,latest),
        ('controller','/navigation/controller_status',String,latch),('safety','/safety/status',String,latest)]:
        n.create_subscription(kind,topic,lambda m,k=key:rx(k,m),qos)
    goal=n.create_publisher(PoseStamped,'/goal_pose',1)
    def value(key):
        msg=data.get(key)
        return json.loads(msg.data) if isinstance(msg,String) else message_to_ordereddict(msg) if msg else None
    def call(service):
        client=n.create_client(Trigger,service)
        if not client.wait_for_service(timeout_sec=2.):raise RuntimeError('Service unavailable: '+service)
        future=client.call_async(Trigger.Request());end=time.monotonic()+3.
        while not future.done() and time.monotonic()<end:rclpy.spin_once(n,timeout_sec=.02)
        if not future.done() or not future.result().success:raise RuntimeError(service+': '+str(future.result()))
        print(service,future.result().message,flush=True);n.destroy_client(client)
    active_seen=False;finished=False;goal_sent=False;goal_sent_at=0.;resumed=False;stop_since=None;last=0.;events=[];positions=[];peak=0.;end_reason='TIMEOUT'
    stream=(out/(args.name+'.jsonl')).open('w')
    paths=(out/(args.name+'_paths.jsonl')).open('w')
    inputs=(out/(args.name+'_inputs.jsonl')).open('w') if args.record_inputs else None
    try:
        while time.monotonic()-started<args.seconds:
            rclpy.spin_once(n,timeout_sec=.01);now=time.monotonic()
            state=data.get('state');safety=value('safety');controller=value('controller') or {};execution=value('execution') or {};decision=value('decision') or {}
            if state is None:continue
            if args.restore_goal and not goal_sent and now-started>4. and now-received.get('state',0)<.15 and goal.get_subscription_count():
                target=args.goal or saved['waypoints'][-1];m=PoseStamped();m.header.frame_id=saved['frame'];m.header.stamp=n.get_clock().now().to_msg()
                m.pose.position.x=target[0];m.pose.position.y=target[1];m.pose.orientation.z=math.sin(target[2]/2);m.pose.orientation.w=math.cos(target[2]/2)
                goal.publish(m);goal_sent=True;goal_sent_at=now;print('Restored saved destination',target,flush=True)
            if args.resume and not resumed and now-started>5.:
                action=resume_action(controller,safety,state.twist.linear.x,now-received.get('controller',0.),
                    state_age=now-received.get('state',0.),safety_age=now-received.get('safety',0.))
                if action=='ALREADY_ACTIVE':
                    resumed=True;print('Controller already auto-started; no reset/start request needed',flush=True)
                elif action=='WAIT':
                    if now-started>12.:raise RuntimeError('Fresh clear stopped safety state unavailable; no reset/start performed')
                elif args.restore_goal and not goal_sent:pass
                else:
                    if safety.get('emergency_latched'):call('/safety/reset')
                    # Let the reset status reach the tracker before starting.
                    until=time.monotonic()+.3
                    while time.monotonic()<until:rclpy.spin_once(n,timeout_sec=.02)
                    current_time=time.monotonic();controller=value('controller') or {};safety=value('safety')
                    state=data['state']
                    action=resume_action(controller,safety,state.twist.linear.x,current_time-received.get('controller',0.),
                        state_age=current_time-received.get('state',0.),safety_age=current_time-received.get('safety',0.))
                    if action=='START':call('/mgeo/start');resumed=True
                    elif action=='ALREADY_ACTIVE':resumed=True
            if now-last<.1:continue
            last=now;p=state.pose.position;q=state.pose.orientation;yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z));speed=state.twist.linear.x
            positions.append([now-started,p.x,p.y,yaw,speed]);peak=max(peak,speed*3.6)
            row=dict(elapsed_s=now-started,wall=time.time(),pose=[p.x,p.y,yaw,speed],controller=controller,safety=safety,execution=execution,
                     control=value('control'),safe_control=value('safe_control'),selection=value('selection'),
                     occupancy_timing=value('occupancy_timing'),
                     decision={k:decision.get(k) for k in ('status','execution_state','execution_reason','selected_index','counts','reference','turn_connector',
                         'async_turn_fit','processing_ms','execution_processing_ms','total_processing_ms')},
                     candidates=[{k:c.get(k) for k in ('index','state','offset_m','blocking_obstacle_ids','execution_reason','first_collision_distance_m')} for c in decision.get('candidates',[])])
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
            active_seen|=bool(controller.get('active'))
            if goal_sent and not active_seen and now-goal_sent_at>12.:
                path=out/(args.name+'_initial_block.json')
                path.write_text(json.dumps(dict(wall=time.time(),messages={k:value(k) for k in data}),indent=2));events.append(str(path))
                end_reason='INITIAL_START_BLOCKED';break
            if controller.get('active'):stop_since=None
            elif active_seen:
                if stop_since is None:
                    stop_since=now;path=out/(args.name+f'_stop_{len(events)}.json')
                    path.write_text(json.dumps(dict(wall=time.time(),messages={k:value(k) for k in data}),indent=2));events.append(str(path))
                    print('Stopped:',controller.get('message'),execution.get('reason'),flush=True)
                if controller.get('message')=='FINISHED' or execution.get('reason')=='FINISHED':finished=True;end_reason='DESTINATION_REACHED';break
                if safety and safety.get('emergency_latched'):end_reason='EMERGENCY_LATCH';break
                if now-stop_since>12.:end_reason='PERSISTENT_STOP';break
            if int(now-started)%10==0 and now-started-int(now-started)<.12:print(json.dumps(row),flush=True)
        result=dict(real_morai=True,finished=finished,reason=end_reason,active_seen=active_seen,peak_speed_kmh=peak,elapsed_s=time.monotonic()-started,positions=positions,events=events,
                    last_messages={k:value(k) for k in data})
        (out/(args.name+'_result.json')).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k not in ('last_messages','positions')}),flush=True)
    finally:
        if (args.resume or args.restore_goal) and not finished:
            try:call('/mgeo/stop')
            except RuntimeError as error:print(error,flush=True)
        stream.close();paths.close()
        if inputs is not None:inputs.close()
        n.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
