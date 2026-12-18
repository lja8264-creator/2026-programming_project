#!/usr/bin/env python3
"""Isolated ROS nodes + UDP kinematic vehicle; NEVER simulator command ports."""
import os
os.environ['ROS_DOMAIN_ID']='114';os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE']='LOCALHOST';os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.pop('ROS_STATIC_PEERS',None)
import argparse,copy,json,math,signal,socket,struct,subprocess,tempfile,time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.qos import QoSProfile,DurabilityPolicy
from geometry_msgs.msg import Point,PoseStamped,Vector3
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import TrackedObstacle,TrackedObstacles,LocalPlan,CmdAndPoseVel
from morai_navigation.lattice_inspection import InspectionConfig
from morai_common.collision import collides


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speed-kmh',type=float,default=30.)
    parser.add_argument('--require-continuous',action='store_true',help='Reject mid-mission planner/controller stops in this private fixture')
    args=parser.parse_args()
    if not math.isfinite(args.speed_kmh) or not 0<args.speed_kmh<=50.:
        parser.error('speed must be in (0,50] km/h')
    root=Path(__file__).resolve().parents[1]
    sink=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sink.bind(('127.0.0.1',0));sink.setblocking(False)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:probe.bind(('127.0.0.1',0));status_port=probe.getsockname()[1]
    assert sink.getsockname()[1]!=9093 and status_port!=9094
    sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    folder=tempfile.TemporaryDirectory(prefix='local-follow-test-');mapdir=Path(folder.name);rows=[];nodes=[]
    for key,y,left,right in [('a',0.,'b','c'),('b',3.5,None,'a'),('c',-3.5,'a',None)]:
        points=[[float(x),y,0.] for x in range(-20,201)]
        rows.append(dict(idx=key,from_node_idx=key+'0',to_node_idx=key+'1',points=points,width_start=3.5,width_end=3.5,
            can_move_left_lane=bool(left),left_lane_change_dst_link_idx=left,can_move_right_lane=bool(right),right_lane_change_dst_link_idx=right))
        nodes.extend([dict(idx=key+'0',point=points[0]),dict(idx=key+'1',point=points[-1])])
    for name,data in [('link_set',rows),('node_set',nodes),('lane_boundary_set',[])]:
        (mapdir/(name+'.json')).write_text(json.dumps(data))
    log=(root/'verification/lattice_follow_integration.log').open('w')
    command=['ros2','launch','morai_bringup','navigation.launch.py','inspection_only:=false','follow_lattice_route:=true',
        'lattice_enabled:=true','drive_enabled:=true','auto_start:=true','fixed_speed:=false','camera:=false','rviz:=false',
        f'map_path:={mapdir}',f'status_port:={status_port}',f'command_port:={sink.getsockname()[1]}',f'global_curve_seed_path:={mapdir}/global_seed.json',f'save_path:={mapdir}/route.json']
    if args.speed_kmh!=30.:
        command+=['fixed_speed:=true',f'max_speed_kmh:={args.speed_kmh}',
                  'maximum_horizon_m:=100.0','horizon_time_s:=8.0']
    proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    rclpy.init();n=rclpy.create_node('local_follow_fixture');data={};states=[];decision_events=[];control_stops=[]
    fixture_started=time.monotonic()
    latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    def status(key,msg):
        value=json.loads(msg.data);previous=data.get(key)or{};data[key]=value
        if key=='decision' and value.get('execution_state') and (not states or states[-1]!=value['execution_state']):
            states.append(value['execution_state'])
            decision_events.append(dict(elapsed_s=time.monotonic()-fixture_started,pose_x=float(pose[0]),
                state=value['execution_state'],reason=value.get('execution_reason'),
                input_age_s=value.get('execution_obstacle_age_s'),processing_ms=value.get('total_processing_ms')))
        if key=='controller' and previous.get('active') and not value.get('active'):
            control_stops.append(dict(elapsed_s=time.monotonic()-fixture_started,pose_x=float(pose[0]),reason=value.get('message')))
    for key,topic in [('decision','/planning/decision_status'),('controller','/navigation/controller_status'),('safety','/safety/status')]:
        n.create_subscription(String,topic,lambda m,k=key:status(k,m),latch if key!='safety' else 1)
    n.create_subscription(LocalPlan,'/planning/local_plan_candidate',lambda m:data.update(candidate_stamp=m.header.stamp),1)
    n.create_subscription(CmdAndPoseVel,'/vehicle/state',lambda m:data.update(state_stamp=m.header.stamp),1)
    goal_pub=n.create_publisher(PoseStamped,'/goal_pose',1);obs_pub=n.create_publisher(TrackedObstacles,'/perception/planning_obstacles',1)
    stop=n.create_client(Trigger,'/mgeo/stop');pose=np.zeros(4);speed=0.;steer=0.;counter=0;last=time.monotonic();last_obs=0.
    packets=0;moving_packets=0;goal_sent=False;cfg=InspectionConfig();ob=dict(id=1,center=np.array([25.,0.,1.]),size=np.array([4.,1.8,1.5]),yaw=0.)
    def step():
        nonlocal last,speed,steer,counter,last_obs,packets,moving_packets
        rclpy.spin_once(n,timeout_sec=.01);now=time.monotonic();dt=min(.1,now-last);last=now
        while True:
            try:packet=sink.recv(4096)
            except BlockingIOError:break
            ctrl,gear,kind,velocity,accel,throttle,brake,angle=struct.unpack_from('<BBBfffff',packet,30)
            # The production bridge also emits MORAI acceleration commands.
            # Integrate those against measured plant speed, preserving the
            # fixture's acceleration bounds below and stop/throttle authority.
            speed=(velocity/3.6 if kind==2 else
                   max(0.,pose[3]+accel*dt) if kind==3 else 0.)
            steer=-angle;packets+=1
            if speed>0:
                assert goal_sent,'Moved without a destination';moving_packets+=1
        pose[3]+=np.clip(speed-pose[3],-3*dt,dt)
        pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*dt
        pose[2]+=pose[3]/2.7*math.tan(steer*math.radians(36.25))*dt
        assert not collides(pose[None,:2],pose[None,2],[ob],cfg),('Collision',pose)
        counter+=1;packet=bytearray(245);packet[:11]=b'#MoraiInfo$';struct.pack_into('<I',packet,11,216)
        struct.pack_into('<Q',packet,27,counter);struct.pack_into('<f',packet,37,pose[3]*3.6);struct.pack_into('<i',packet,41,1)
        struct.pack_into('<6f',packet,77,pose[0],pose[1],0.,0.,0.,math.degrees(pose[2]));packet[-2:]=b'\r\n'
        sender.sendto(packet,('127.0.0.1',status_port))
        if now-last_obs>.08:
            last_obs=now;msg=TrackedObstacles();msg.header.frame_id='mgeo_local';msg.header.stamp=n.get_clock().now().to_msg();msg.valid=True;msg.map_id=1
            item=TrackedObstacle();item.id=1;item.pose.position=Point(x=25.,z=1.);item.pose.orientation.w=1.;item.size=Vector3(x=4.,y=1.8,z=1.5)
            item.last_observed_stamp=msg.header.stamp;item.occupied_footprint=[Point(x=x,y=y) for x,y in [(23.,-.9),(27.,-.9),(27.,.9),(23.,.9)]]
            msg.objects=[item];obs_pub.publish(msg)
        assert proc.poll() is None,'Launch failed'
        assert not data.get('safety',{}).get('emergency_latched'),data.get('safety')
    begin=time.monotonic();max_lateral=0.;paused_pid=None;pause_until=0.;pause_done=False;pause_packets=0
    try:
        # Acceleration-mode startup is slower than instantaneous velocity
        # commands; allow the same distance-based acceptance gates to finish.
        while time.monotonic()-begin<65.:
            step();max_lateral=max(max_lateral,abs(pose[1]))
            if paused_pid is not None:
                if time.monotonic()<pause_until:
                    assert data.get('controller',{}).get('active'),'Stopped during bounded replanning delay'
                    assert speed>0.,'Zero command during replanning delay';pause_packets+=1
                else:os.kill(paused_pid,signal.SIGCONT);paused_pid=None;pause_done=True
            if not pause_done and paused_pid is None and pose[0]>55. and data.get('decision',{}).get('execution_state')=='FOLLOW_GLOBAL':
                stamp=data.get('candidate_stamp');age=n.get_clock().now().nanoseconds/1e9-(stamp.sec+stamp.nanosec/1e9) if stamp else 99.
                if age<.08 and data.get('controller',{}).get('active'):
                    children=subprocess.check_output(['pgrep','-P',str(proc.pid)],text=True).split()
                    selected=[int(pid) for pid in children if b'lattice_route_planner' in Path('/proc',pid,'cmdline').read_bytes()]
                    assert len(selected)==1;paused_pid=selected[0];os.kill(paused_pid,signal.SIGSTOP);pause_until=time.monotonic()+.65
            state_stamp=data.get('state_stamp');state_age=n.get_clock().now().nanoseconds/1e9-(state_stamp.sec+state_stamp.nanosec/1e9) if state_stamp else 99.
            if not goal_sent and time.monotonic()-begin>4. and state_age<.1 and goal_pub.get_subscription_count():
                goal=PoseStamped();goal.header.frame_id='mgeo_local';goal.header.stamp=n.get_clock().now().to_msg();goal.pose.position.x=130.;goal.pose.orientation.w=1.
                goal_pub.publish(goal);goal_sent=True
            if pose[0]>75. and data.get('decision',{}).get('execution_state')=='FOLLOW_GLOBAL':break
        assert pose[0]>75. and max_lateral>2.,(pose,data)
        assert all(s in states for s in ('FOLLOW_LOCAL','RETURN_GLOBAL','FOLLOW_GLOBAL')),states
        assert moving_packets>50 and abs(pose[1])<.25 and abs(pose[2])<math.radians(8.),pose
        assert pause_done and pause_packets>10,'Bounded slow-planner continuity test did not run'
        intermediate_stops=[e for e in control_stops if 2.<e['pose_x']<75.]
        if args.require_continuous:assert not intermediate_stops,intermediate_stops
        assert stop.service_is_ready();future=stop.call_async(Trigger.Request());deadline=time.monotonic()+2.
        while not future.done() and time.monotonic()<deadline:step()
        assert future.done() and future.result().success
        result=dict(passed=True,synthetic_vehicle_only=True,domain=114,private_udp_port=sink.getsockname()[1],
            requested_cruise_kmh=args.speed_kmh,auto_start_from_goal=True,states=states,final_pose=pose.tolist(),max_lateral_m=max_lateral,packets=packets,moving_packets=moving_packets,
            decision_events=decision_events,intermediate_control_stops=intermediate_stops,strict_continuity=args.require_continuous,
            continuous_during_planner_pause_s=.65,planner_pause_samples=pause_packets)
        (root/'verification/lattice_follow_integration.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    finally:
        if paused_pid is not None:os.kill(paused_pid,signal.SIGCONT)
        n.destroy_node();rclpy.shutdown();sender.close();sink.close()
        proc.send_signal(signal.SIGINT)
        try:proc.wait(timeout=6.)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5.)
        log.close();folder.cleanup()


if __name__=='__main__':main()
