"""MORAI-only guarded parking trial. Defaults to shadow; --active owns UDP.

Source-time obstacle occupancy, fresh measured pose/steering/gear, the verified
map and start, and one validated static path are mandatory. No policy learning.
"""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
import numpy as np
from .trial_core import TrialController,GearGuard,LaunchGuard,CommandedMotionClock,braking_clear
from .morai_commission import compare_paint
from .geometry import rotation
from .learning import write_json
from .state_sync import MeasuredStatePairs
from .maneuver_speed import observed_speed_limit


def recoverable_observation_error(error):
    """Only known input gaps may enter the existing braked recovery window."""
    message=str(error)
    # Both the tracker decoder and occupancy bridge can wrap the same cause.
    # Unwrap only their known prefixes, then require an exact known gap cause.
    for _ in range(8):
        prefix=next((p for p in ('Canonical obstacle input invalid: ','Raw obstacle input invalid: ','LIDAR INVALID: ')
                     if message.startswith(p)),None)
        if prefix is None:break
        message=message[len(prefix):]
    return message in {
        'Canonical obstacle input stale','STALE_OBSTACLE_RECEIPT',
        'STALE_STATE_OR_TELEMETRY','INVALID_OR_STALE_LIDAR_SCAN',
        'WAIT_SYNCHRONIZED_STATE_AND_STEERING',
        'Tracked obstacle input missing/stale','Raw obstacle input stale',
        'STALE_LIDAR','LIDAR STALE',
    }


def command_processes():
    import psutil
    found={}
    for p in psutil.process_iter(['pid','cmdline','create_time']):
        if p.pid==os.getpid():continue
        args=p.info['cmdline'] or []
        if any(Path(x).name in ('vehicle_command_bridge','parking_mission_node') or x in ('parking_rl.morai_drive_probe','parking_rl.morai_live','parking_rl.direct_session') for x in args):found[p.pid]=p.info
    # ros2 run is a waiting launcher, not a second UDP sender. Exclude it only
    # when its direct child is the exact requested executable with identical args.
    for pid,info in list(found.items()):
        args=info['cmdline']
        for i,arg in enumerate(args):
            if Path(arg).name!='ros2' or args[i+1:i+3]!=['run','morai_vehicle_interface']:continue
            if len(args)<=i+3 or args[i+3]!='vehicle_command_bridge':continue
            try:
                for child in psutil.Process(pid).children(recursive=False):
                    child_info=found.get(child.pid)
                    if child_info is None:continue
                    child_args=child_info['cmdline']
                    if any(Path(x).name=='vehicle_command_bridge' and child_args[j+1:]==args[i+4:] for j,x in enumerate(child_args)):
                        found.pop(pid,None);break
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    return found


def wait_stopped_owner(pid,created,timeout=1.):
    """SIGSTOP delivery is asynchronous: acknowledge it before arming a sender."""
    import psutil
    deadline=time.monotonic()+timeout
    while True:
        process=psutil.Process(pid)
        if process.create_time()!=created:raise ValueError('BRIDGE_PID_CHANGED')
        if process.status()==psutil.STATUS_STOPPED:return
        if time.monotonic()>=deadline:raise ValueError('COMMAND_OWNER_STOP_TIMEOUT')
        time.sleep(.005)


def sensor_publisher_name(node,topic):
    publishers=node.get_publishers_info_by_topic(topic)
    if len(publishers)!=1:raise ValueError('AMBIGUOUS_LIDAR_PUBLISHER')
    pub=publishers[0]
    if 'UNKNOWN' not in pub.node_name.upper() and 'UNKNOWN' not in pub.node_namespace.upper():
        return pub.node_namespace.rstrip('/')+'/'+pub.node_name
    # RMW discovery may report an endpoint GID before its node name arrives.
    # Resolve through the observed graph, never a guessed detector name.
    candidates=[]
    for name,namespace in node.get_node_names_and_namespaces():
        try:topics=node.get_publisher_names_and_types_by_node(name,namespace)
        except Exception:continue
        if any(t==topic for t,_ in topics):candidates.append(namespace.rstrip('/')+'/'+name)
    if len(set(candidates))!=1:raise ValueError('WAIT_LIDAR_PUBLISHER_IDENTITY')
    return candidates[0]


def brake_preserving_requested_gear(sender,steer,observed_gear,control=None):
    # Observation failure may occur while a D/R request is in flight. The last
    # observed gear can then be older than the command already sent to MORAI.
    gear=sender.last[1] if sender.last is not None else observed_gear
    sender.send(0.,steer,gear,True)
    if control is not None:
        # Gym's invalid-input branch records its applied zero-speed target.
        # Keep the same history meaning after a live sensor/pilot brake.
        control.env.last_action=np.array([steer/control.c['max_steer'],0.],np.float32)
    return gear


def preflight_sample(read,check_start,pump,timeout=3.,clock=time.monotonic):
    """Wait for real fresh input before ownership; never relax validity checks."""
    deadline=clock()+timeout
    while True:
        pump(.01)
        try:
            result=read();check_start();return result
        except ValueError as exc:
            if not recoverable_observation_error(exc):raise
            if clock()>=deadline:raise ValueError('PREFLIGHT_READINESS_TIMEOUT: '+str(exc)) from exc


def run(report,trajectory,output,active=False,bridge_pid=None,seconds=200.,ownership_from=None,control=None):
    if not math.isfinite(seconds) or not 0<seconds<=240:raise ValueError('Trial duration must be <=240s')
    root=Path(output)
    if root.exists():raise ValueError('Preserve trials: use a new output directory')
    root.mkdir(parents=True)
    strategy=json.loads(Path(report).read_text()).get('spec',{}).get('control_strategy')
    if control is not None:
        if strategy!='ppo_only_trial' or control.spec.get('control_strategy')!=strategy:raise ValueError('Reused controller must be the frozen direct PPO')
        if control.validation!=json.loads(Path(report).read_text()):raise ValueError('Reused controller report differs')
    elif strategy=='ppo_only_trial':
        from .direct_live import DirectTrialController
        control=DirectTrialController(report,trajectory)
    else:control=TrialController(report,trajectory)
    guard=GearGuard(post_ack_dwell_s=1. if strategy=='ppo_only_trial' else .5 if strategy=='positioning_then_ppo' else 0.)
    launch=LaunchGuard(steering_mode=control.env.config.get('direct_ppo',{}).get(
        'launch_steering_mode','settle_before_motion')) if strategy=='ppo_only_trial' else None
    pilot_clock=CommandedMotionClock()
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    from rosidl_runtime_py.convert import message_to_ordereddict
    from vehicle_state_interface_msgs.msg import CmdAndPoseVel,TrackedObstacles,LidarObstacles
    from std_msgs.msg import String
    from visualization_msgs.msg import MarkerArray
    from rcl_interfaces.srv import GetParameters
    from morai_common.occupancy import decode_occupancy
    from morai_common.collision import collision_mask
    from morai_common.safety import VehicleEnvelope
    from .udp_watchdog import WatchdogSender
    rclpy.init();node=Node('parking_rl_guarded_trial');latest={};rx={};map_ok=False;map_error=None
    stream=(root/'events.jsonl').open('w');status_path=root/'latest.json';sender=None;paused=False;resumed=False;lease=None
    data_lock=threading.Lock();log_lock=threading.Lock();state_pairs=MeasuredStatePairs()
    ownership_stop=threading.Event();ownership_worker=None;ownership_state=dict(error=None,stamp=0.)
    original_drive=None;bridge_identity=None;last_wire=1;last_steer=0.;result='preflight';fault=None;counts=0;pilot_verified=False
    def log(kind,**data):
        with log_lock:
            stream.write(json.dumps(dict(kind=kind,ros_s=node.get_clock().now().nanoseconds/1e9,monotonic_s=time.monotonic(),**data),allow_nan=False)+'\n');stream.flush()
    def callback(key,msg):
        received=time.monotonic()
        try:
            decoded=message_to_ordereddict(msg) if key=='state' else json.loads(msg.data) if key=='telemetry' else None
            with data_lock:
                if decoded is not None:state_pairs.push(key,decoded,received)
                latest[key]=msg;rx[key]=received
        except (ValueError,KeyError,TypeError) as exc:
            with data_lock:
                latest.pop(key,None);rx.pop(key,None)
                if key in state_pairs.buffers:state_pairs.buffers[key].clear()
            log('invalid_measured_input',topic=key,error=str(exc));return
        if key=='raw':
            log('input',topic=key,data=dict(valid=msg.valid,status=msg.status,input_points=msg.input_point_count,
                stamp_sec=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,frame=msg.header.frame_id,objects=len(msg.objects)))
        else:log('input',topic=key,data=message_to_ordereddict(msg))
    qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
    subs=[node.create_subscription(kind,topic,lambda msg,key=key:callback(key,msg),qos) for key,topic,kind in [
        ('state','/vehicle/state',CmdAndPoseVel),('telemetry','/vehicle/parking_telemetry',String),
        ('obstacles','/safety/current_obstacles',TrackedObstacles),('raw','/perception/lidar_obstacles',LidarObstacles)]]
    def paint(msg):
        nonlocal map_ok,map_error
        from .rviz_layout import marker_points
        markers=[]
        for m in msg.markers:
            p=m.pose.position;q=m.pose.orientation
            markers.append(dict(frame=m.header.frame_id,ns=m.ns,id=m.id,type=m.type,action=m.action,
                position=[p.x,p.y,p.z],quaternion=[q.x,q.y,q.z,q.w],scale=[m.scale.x,m.scale.y,m.scale.z],points=[[p.x,p.y,p.z] for p in m.points]))
        try:map_ok=compare_paint(control.env.config,dict(topics={'/parking/paint_map':markers}))['geometry_matches'];map_error=None if map_ok else 'LIVE_MAP_CHANGED'
        except (ValueError,KeyError) as exc:map_ok=False;map_error=str(exc)
    subs.append(node.create_subscription(MarkerArray,'/parking/paint_map',paint,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)))
    from rclpy.executors import SingleThreadedExecutor
    executor=SingleThreadedExecutor();executor.add_node(node)
    def receive_loop():
        try:executor.spin()
        except rclpy.executors.ExternalShutdownException:pass
    worker=threading.Thread(target=receive_loop,daemon=True);worker.start()
    def spin(t=.01):time.sleep(t)
    def parameters(name,names):
        client=node.create_client(GetParameters,name.rstrip('/')+'/get_parameters')
        if not client.wait_for_service(timeout_sec=2):raise ValueError('PARAMETER_SERVICE_MISSING '+name)
        request=GetParameters.Request();request.names=names;future=client.call_async(request)
        end=time.monotonic()+2.
        while not future.done() and time.monotonic()<end:spin(.02)
        if not future.done() or future.result() is None:raise ValueError('PARAMETER_QUERY_TIMEOUT '+name)
        values={}
        for key,v in zip(names,future.result().values):
            if v.type not in (1,2,3,4):raise ValueError('UNSET_PARAMETER '+name+'/'+key)
            values[key]={1:v.bool_value,2:v.integer_value,3:v.double_value,4:v.string_value}[v.type]
        return values
    def sample():
        with data_lock:
            messages=dict(latest);receipts=dict(rx)
            if not all(k in messages for k in ('state','telemetry','obstacles','raw')):raise ValueError('WAIT_REQUIRED_INPUTS')
            now=node.get_clock().now().nanoseconds/1e9;mono=time.monotonic()
            state,tel,paired_receipt_ages,sync_info=state_pairs.read(now,mono)
        raw=messages['raw'];stamp=raw.header.stamp.sec+raw.header.stamp.nanosec/1e9
        if not raw.valid or raw.status!='OK' or raw.header.frame_id!='base_link' or raw.input_point_count<100 or not 0<=now-stamp<=.4 or mono-receipts['raw']>.4:raise ValueError('INVALID_OR_STALE_LIDAR_SCAN')
        if mono-receipts['obstacles']>.4:raise ValueError('STALE_OBSTACLE_RECEIPT')
        objects,key=decode_occupancy(messages['obstacles'],now,'mgeo_local',1,max_age=.4)
        if not map_ok:raise ValueError(map_error or 'WAIT_VERIFIED_MAP')
        info=control.observe(state,tel,objects,now,paired_receipt_ages)
        info['input_sync']=sync_info
        return info,tel,objects,now,mono,now-(key[0]+key[1]/1e9)
    def stop_packet():
        pilot_clock.observe(time.monotonic(),False)
        if sender is not None:brake_preserving_requested_gear(sender,last_steer,last_wire,control)
    def interrupt(*_):raise KeyboardInterrupt('Trial interrupted')
    signal.signal(signal.SIGTERM,interrupt)
    norm_count=control.rear.norm.obs_rms.count if control.rear.norm is not None else None
    begin=time.monotonic();start=None;pilot_stop=None;last_ownership=0.;next_tick=begin
    no_motion_since=None;steer_error_since=None;previous_target_steer=None
    wait_since=None;fresh_since=None;reobservations=0
    try:
        deadline=begin+12
        while True:
            spin(.02)
            try:info,tel,objects,now,mono,sensor_age=sample();control.check_start();break
            except (ValueError,KeyError,TypeError) as exc:
                if time.monotonic()>deadline:raise ValueError('PREFLIGHT: '+str(exc))
        last_wire=tel['gear'];last_steer=control.env.state.steer
        if last_wire not in (1,2,4) or abs(control.env.state.speed)>.025:raise ValueError('START_NOT_STOPPED_OR_GEAR_INVALID')
        identity_deadline=time.monotonic()+5.
        while True:
            try:sensor_name=sensor_publisher_name(node,'/perception/lidar_obstacles');break
            except ValueError as exc:
                if str(exc)!='WAIT_LIDAR_PUBLISHER_IDENTITY' or time.monotonic()>identity_deadline:raise
                spin(.05)
        coverage=parameters(sensor_name,['x_min','x_max','y_min','y_max','target_frame'])
        if coverage['target_frame']!='base_link' or coverage['x_min']>-3. or coverage['x_max']<5. or coverage['y_min']>-3. or coverage['y_max']<3.:raise ValueError('INSUFFICIENT_BIDIRECTIONAL_SENSOR_ROI')
        log('sensor_roi',node=sensor_name,parameters=coverage)
        envelope=VehicleEnvelope(front=control.c['front'],rear=control.c['rear'],half_width=control.c['width']/2,margin=.1,step=.02,continuous_polygon_sweep=True)
        if strategy!='ppo_only_trial':
            pathxy=control.path[:,:2]@rotation(control.world_yaw).T+control.origin;pathyaw=control.path[:,2]+control.world_yaw
            if collision_mask(pathxy,pathyaw,objects,envelope).any():raise ValueError('VALIDATED_PATH_NOW_OCCUPIED')
        if strategy=='ppo_only_trial':control.map_braking_clear(0.,last_steer,sensor_age)
        braking_clear(info['world_pose'],control.env.state.speed,0.,last_steer,last_steer,objects,control.c,sensor_age)
        log('preflight_passed',active=active,start=info,obstacle_count=len(objects))
        if active:
            lease=Path('/tmp/morai_parking_udp_9093.lock').open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            processes=command_processes()
            prior=None
            if ownership_from:
                prior_root=Path(ownership_from);prior=json.loads((prior_root/'summary.json').read_text())
                evidence=[json.loads(x) for x in (prior_root/'events.jsonl').read_text().splitlines()]
                prior_owner=next(x for x in reversed(evidence) if x['kind']=='ownership')
                if not prior['bridge_paused'] or prior['bridge_resumed']:raise ValueError('PRIOR_BRIDGE_NOT_OWNED')
                bridge_pid=prior['bridge_pid']
                if bridge_pid!=prior_owner['paused_bridge_pid'] or bridge_pid not in processes or processes[bridge_pid]['create_time']!=prior_owner['bridge_create_time']:raise ValueError('PRIOR_BRIDGE_IDENTITY_CHANGED')
            if bridge_pid is None and len(processes)==1:bridge_pid=next(iter(processes))
            if bridge_pid is None or set(processes)!={bridge_pid} or not any(Path(x).name=='vehicle_command_bridge' for x in processes[bridge_pid]['cmdline']):raise ValueError('EXCLUSIVE_COMMAND_OWNERSHIP_NOT_VERIFIED')
            bridge_identity=processes[bridge_pid]
            import psutil
            process=psutil.Process(bridge_pid)
            if prior is not None:
                if process.status()!=psutil.STATUS_STOPPED:raise ValueError('PRIOR_BRIDGE_NOT_STOPPED')
                saved=[x['parameters'] for x in evidence if x['kind']=='road_bridge_parameters']
                original_drive=saved[-1] if saved else dict(drive_enabled=True,sim_ip='127.0.0.1',command_port=9093,
                    provenance='Endpoint passed prior ownership preflight; enabled assumed true to keep bridge stopped')
            else:
                if process.status()==psutil.STATUS_STOPPED:raise ValueError('ROAD_BRIDGE_STOPPED_WITHOUT_OWNERSHIP_EVIDENCE')
                original_drive=parameters('/vehicle_command_bridge',['drive_enabled','sim_ip','command_port'])
            if original_drive['sim_ip']!='127.0.0.1' or original_drive['command_port']!=9093:raise ValueError('SIMULATOR_ENDPOINT_DIFFERS')
            info,tel,objects,now,mono,sensor_age=preflight_sample(sample,control.check_start,spin)
            if psutil.Process(bridge_pid).create_time()!=bridge_identity['create_time']:raise ValueError('BRIDGE_PID_CHANGED')
            log('road_bridge_parameters',parameters=original_drive)
            if prior is None:os.kill(bridge_pid,signal.SIGSTOP)
            paused=True
            wait_stopped_owner(bridge_pid,bridge_identity['create_time'])
            log('ownership',paused_bridge_pid=bridge_pid,bridge_create_time=bridge_identity['create_time'])
            def monitor_ownership():
                while not ownership_stop.is_set():
                    try:
                        p=psutil.Process(bridge_pid)
                        status=p.status();same_identity=p.create_time()==bridge_identity['create_time'];owners=set(command_processes())
                        error=None if same_identity and status==psutil.STATUS_STOPPED and owners=={bridge_pid} else 'COMMAND_OWNERSHIP_LOST'
                        if error and ownership_state['error'] is None:log('ownership_fault',owner_status=status,same_identity=same_identity,command_pids=sorted(owners))
                    except (psutil.Error,OSError):error='COMMAND_OWNER_PROCESS_LOST'
                    if error:ownership_state['error']=error
                    ownership_state['stamp']=time.monotonic()
                    ownership_stop.wait(.5)
            ownership_worker=threading.Thread(target=monitor_ownership,daemon=True);ownership_worker.start()
            sender=WatchdogSender(('127.0.0.1',9093),root/'udp_sender.jsonl',speed_limit_mps=control.speed_cap,
                                  max_steer_rad=control.c['max_steer'])
            # The sender starts unarmed. Revalidate after its startup delay.
            refresh_end=time.monotonic()+3.
            while True:
                spin(.01)
                try:info,tel,objects,now,mono,sensor_age=sample();control.check_start();break
                except ValueError:
                    if time.monotonic()>=refresh_end:raise
        initialization=control.env.config.get('direct_ppo',{}).get('stopped_initialization')
        if active and initialization is not None and not control.env.parking_geometry():
            target_gear=initialization['wire_gear'];target_steer=float(initialization['front_steer_rad'])
            if target_gear not in (2,4) or not math.isfinite(target_steer) or abs(target_steer)>control.c['max_steer']:
                raise ValueError('INVALID_STOPPED_INITIALIZATION')
            log('stopped_initialization',gear=target_gear,steer=target_steer,
                scope='Zero speed and braking only; explicit experimental reset, not a PPO driving action')
            deadline=time.monotonic()+5.;stable_since=None
            while True:
                if time.monotonic()>deadline:raise ValueError('STOPPED_INITIALIZATION_TIMEOUT')
                spin(.02)
                try:info,tel,objects,now,mono,sensor_age=sample();control.check_start()
                except ValueError as exc:
                    if not recoverable_observation_error(exc):raise
                    stable_since=None;stop_packet();continue
                if abs(control.env.state.speed)>.025:raise ValueError('STOPPED_INITIALIZATION_MOVED')
                last_wire=tel['gear'];last_steer=control.env.state.steer
                sender.send(0.,target_steer,target_gear,True)
                ready=last_wire==target_gear and abs(last_steer-target_steer)<=.02
                stable_since=(mono if stable_since is None else stable_since) if ready else None
                if stable_since is not None and mono-stable_since>=1.:break
            log('stopped_initialization_complete',observed=info)
            # Episode-relative history begins after the explicitly logged reset.
            control.env.observed_stopped_time=0.
        start=time.monotonic();result='running';next_tick=start
        while time.monotonic()-start<seconds:
            spin(.005);mono=time.monotonic()
            if mono<next_tick:continue
            next_tick=mono+.04
            if active:
                owner=psutil.Process(bridge_pid)
                if not owner.is_running() or owner.status()!=psutil.STATUS_STOPPED:raise ValueError('COMMAND_OWNER_NOT_STOPPED')
                if ownership_state['error']:raise ValueError(ownership_state['error'])
                if mono-ownership_state['stamp']>2.:raise ValueError('COMMAND_OWNERSHIP_MONITOR_STALE')
            try:info,tel,objects,now,mono,sensor_age=sample()
            except ValueError as exc:
                if not recoverable_observation_error(exc):raise
                if wait_since is None:
                    wait_since=mono;reobservations+=1;log('stop_and_reobserve',reason=str(exc))
                fresh_since=None;control.last_decision=None;control.hold=0.
                if control.gate is not None:control.gate.reset()
                if control.reference is not None:control.reference.low_speed_time=0.
                no_motion_since=None;steer_error_since=None;previous_target_steer=None
                if launch is not None:launch.reset()
                stop_packet()
                if mono-wait_since>2.:raise ValueError('OBSERVATION_RECOVERY_TIMEOUT')
                continue
            last_wire=tel['gear'];last_steer=control.env.state.steer
            if wait_since is not None:
                stop_packet();fresh_since=mono if fresh_since is None else fresh_since
                if mono-wait_since>2.:raise ValueError('OBSERVATION_RECOVERY_TIMEOUT')
                if mono-fresh_since<.3 or abs(control.env.state.speed)>.025:continue
                if active:
                    guard.resume_after_observation_stop(control.env.state.speed,last_wire,sender.last[1],mono)
                log('observations_recovered');wait_since=None;fresh_since=None;control.last_decision=None
            pilot_budget_expired=pilot_clock.elapsed>=8. if strategy=='ppo_only_trial' else mono-start>=8.
            if active and not pilot_verified and (pilot_budget_expired or np.linalg.norm([control.env.state.x-control.initial['x'],control.env.state.y-control.initial['y']])>=.4):
                braking_clear(info['world_pose'],control.env.state.speed,0.,last_steer,last_steer,objects,control.c,sensor_age)
                if pilot_stop is None:pilot_stop=mono;log('pilot_braking')
                if launch is not None:launch.reset()
                stop_packet()
                if mono-pilot_stop>1. and abs(control.env.state.speed)<.025:
                    distance=float(np.linalg.norm([control.env.state.x-control.initial['x'],control.env.state.y-control.initial['y']]))
                    independent_ppo=control.spec.get('control_strategy') in ('positioning_then_ppo','ppo_only_trial') and control.switched
                    if distance<.03 or (not independent_ppo and (info['path_error_m']>.12 or info['path_yaw_error_rad']>.10)):raise ValueError('BOUNDED_PILOT_TRACKING_FAILED')
                    pilot_verified=True;control.last_decision=None;log('pilot_passed',distance_m=distance,tracking=info)
                elif mono-pilot_stop>4.:raise ValueError('PILOT_STOP_FAILED')
                continue
            command=control.decision(mono)
            if strategy=='ppo_only_trial':control.map_braking_clear(command['speed'],command['steer'],sensor_age)
            safety=braking_clear(info['world_pose'],control.env.state.speed,command['speed'],last_steer,command['steer'],objects,control.c,sensor_age)
            parked_hold=control.phase in ('parking_success_hold','already_parked','success')
            output_command=(dict(speed=0.,steer=last_steer,gear=last_wire,stop=True,reason='PARKED_HOLD') if parked_hold else
                guard.apply(control.env.state.speed,last_wire,command['speed'],command['steer'],mono)) if active else dict(
                speed=0.,steer=command['steer'],gear=last_wire,stop=True,reason='SHADOW_ONLY',
                proposed_speed=command['speed'],proposed_gear=4 if command['speed']>.01 else 2 if command['speed']<-.01 else 4 if last_wire==1 else last_wire)
            if active and launch is not None:output_command=launch.apply(output_command,control.env.state.speed,last_steer,mono)
            action_deferred=(control.defer_prepared_motion(mono,command,output_command)
                if active and strategy=='ppo_only_trial' else False)
            if not output_command['stop'] and abs(output_command['speed'])>=.05:
                if abs(control.env.state.speed)>.04 and control.env.state.speed*output_command['speed']<0:raise ValueError('VELOCITY_SIGN_MISMATCH')
                if abs(control.env.state.speed)<.01:
                    no_motion_since=mono if no_motion_since is None else no_motion_since
                    if mono-no_motion_since>3.:raise ValueError('COMMANDED_MOTION_NOT_OBSERVED')
                else:no_motion_since=None
            else:no_motion_since=None
            if previous_target_steer is None or abs(command['steer']-previous_target_steer)>.05:steer_error_since=None
            if active and abs(command['steer']-last_steer)>.1:
                steer_error_since=mono if steer_error_since is None else steer_error_since
                if mono-steer_error_since>1.5:raise ValueError('STEERING_COMMAND_NOT_FOLLOWED')
            else:steer_error_since=None
            previous_target_steer=command['steer']
            if control.phase=='success':output_command.update(speed=0.,stop=True)
            if sender is not None:sender.send(output_command['speed'],output_command['steer'],output_command['gear'],output_command['stop'])
            pilot_clock.observe(time.monotonic(),active and not output_command['stop'] and abs(output_command['speed'])>=.05)
            counts+=1;event=dict(active=active,phase=control.phase,handed_off=control.switched,observed=info,command=output_command,policy_command=command,safety=safety,pilot_verified=pilot_verified,action_deferred_for_preparation=action_deferred)
            log('tick',**event);pending=root/'latest.tmp';pending.write_text(json.dumps(event,indent=2));pending.replace(status_path)
            if control.phase in ('success','already_parked'):result=control.phase;break
        else:result='time_limit'
    except BaseException as exc:
        fault=str(exc);result='stopped_fault';log('fault',error=fault)
    finally:
        if sender is not None:
            try:
                end=time.monotonic()+2.;stopped_since=None
                while time.monotonic()<end:
                    spin(.01);stop_packet()
                    if 'state' in latest and abs(latest['state'].twist.linear.x)<.025:
                        stopped_since=time.monotonic() if stopped_since is None else stopped_since
                        if time.monotonic()-stopped_since>.5:break
                    else:stopped_since=None
                # P is requested only after fresh, measured standstill.
                if stopped_since is not None and time.monotonic()-rx.get('state',0)<.3:
                    end=time.monotonic()+1.5
                    while time.monotonic()<end:
                        spin(.01);sender.send(0.,last_steer,1,True)
                        if 'telemetry' in latest and json.loads(latest['telemetry'].data).get('gear')==1:
                            last_wire=1;break
            except BaseException as exc:log('shutdown_error',error=str(exc))
            finally:
                try:sender.close()
                except BaseException as exc:log('watchdog_close_error',error=str(exc))
        ownership_stop.set()
        if ownership_worker is not None:ownership_worker.join(1.)
        if paused:
            # Do not resume an enabled road sender holding old commands.
            if original_drive is not None and not original_drive['drive_enabled']:
                try:os.kill(bridge_pid,signal.SIGCONT);resumed=True
                except ProcessLookupError:pass
            log('road_bridge_restore',resumed=resumed,paused_pid=bridge_pid)
        sender_lines=sum(1 for _ in (root/'udp_sender.jsonl').open()) if (root/'udp_sender.jsonl').exists() else 0
        fallback=sender.fallback_packets if sender is not None else 0
        final_gear=json.loads(latest['telemetry'].data).get('gear') if 'telemetry' in latest and time.monotonic()-rx.get('telemetry',0)<.3 else None
        summary=dict(result=result,fault=fault,command_transmission=sender_lines+fallback>0,udp_packets=sender_lines+fallback,watchdog_fallback_packets=fallback,active_requested=active,ticks=counts,pilot_verified=pilot_verified,
            handed_off=control.switched,elapsed_wall_s=time.monotonic()-begin,bridge_paused=paused,bridge_resumed=resumed,bridge_pid=bridge_pid,reobservations=reobservations,
            normalization_unchanged=control.rear.norm is None or control.rear.norm.obs_rms.count==norm_count,
            input_source='Fixed map target and measured ego/obstacles; ideal map uncertainty fields, not camera uncertainty',
            command_speed_limit_mps=control.speed_cap,
            observed_speed_abort_mps=observed_speed_limit(control.env.config),
            pilot_commanded_motion_seconds=pilot_clock.elapsed,
            launch_initial_speed_mps=launch.initial_speed if launch is not None else None,
            launch_steering_mode=launch.steering_mode if launch is not None else None,
            launch_acceleration_mps2=launch.acceleration if launch is not None else None,
            final_wire_gear=final_gear,park_acknowledged=final_gear==1,
            paint_acceptance=control.validation.get('paint_acceptance','strict_zero'),
            offline_paint_crossings=control.validation['result'].get('line_crossings'),
            offline_paint_reward=control.validation.get('paint_reward_total'),
            sampled_live_paint_entries=control.line_crossings,
            control_strategy=control.spec.get('control_strategy','legacy_late_handoff'),
            live_map_region_veto=getattr(control,'map_region_veto',True),
            paired_state_samples=state_pairs.paired_samples,state_pair_tolerance_s=state_pairs.tolerance,
            setup_policy_decisions=control.setup_decisions,ppo_policy_decisions=control.ppo_decisions,
            scope='Actual MORAI measured-state trial' if sender is not None else 'Read-only live preflight/shadow; no vehicle commands')
        executor.shutdown(timeout_sec=2.);worker.join(2.)
        write_json(root/'summary.json',summary);stream.close();control.close();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        if lease is not None:lease.close()
        print(json.dumps(summary,indent=2))
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',default='rear_parking/reports/morai_commissioning_v1/current_start_feedback_001/report.json')
    p.add_argument('--trajectory',default='rear_parking/reports/morai_commissioning_v1/current_start_feedback_001/trajectory.json')
    p.add_argument('--output',required=True);p.add_argument('--active',action='store_true');p.add_argument('--bridge-pid',type=int);p.add_argument('--seconds',type=float,default=200.)
    p.add_argument('--ownership-from',help='Prior trial evidence for this exact still-paused bridge PID and creation time')
    a=p.parse_args();result=run(a.report,a.trajectory,a.output,a.active,a.bridge_pid,a.seconds,a.ownership_from)
    if result['result']=='stopped_fault' or a.active and result['result']!='success':raise SystemExit(2)


if __name__=='__main__':main()
