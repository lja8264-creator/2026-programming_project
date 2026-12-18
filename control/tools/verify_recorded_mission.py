#!/usr/bin/env python3
"""Isolated closed-loop recorded-world replay. Never controls live MORAI.

World occupancy snapshots are selected by nearest recorded ego position. This
reuses real scene geometry, not real sensor occlusion or a validated plant.
"""
import argparse,copy,gzip,json,math,os,signal,socket,struct,subprocess,tempfile,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[1];V=ROOT/'verification'


def build_library():
    dest=V/'recorded_static_world_20261102.json.gz'
    if dest.exists():return json.loads(gzip.decompress(dest.read_bytes()))
    frames=[]
    for mission in ['independent_full_live_20261102','latency_remaining_live_20261101']:
        last=None;previous=None
        for line in (V/(mission+'_inputs.jsonl')).open():
            r=json.loads(line)
            if r['key']=='state':last=r['data']
            elif r['key']=='objects' and last and r['data']['valid']:
                p=last['pose']['position'];position=[p['x'],p['y'],p['z']]
                if previous is not None and np.linalg.norm(np.array(position[:2])-previous)<.20:continue
                previous=np.array(position[:2]);msg=r['data'];t=msg['header']['stamp'];t=t['sec']+t['nanosec']/1e9
                ts=last['header']['stamp'];ts=ts['sec']+ts['nanosec']/1e9
                if not 0<=ts-t<=.45:continue
                frames.append(dict(position=position,source_age_s=ts-t,objects=msg,mission=mission))
    library=dict(frames=frames,scope='Recorded static world snapshots; no exact occlusion or plant reproduction')
    dest.write_bytes(gzip.compress(json.dumps(library,separators=(',',':')).encode()));return library


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seconds',type=float,default=260.);ap.add_argument('--name',default='recorded_mission_closed_loop_20261102');ap.add_argument('--steering-lag',type=float,default=.12);args=ap.parse_args()
    os.environ['ROS_DOMAIN_ID']='115';os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE']='LOCALHOST'
    import rclpy
    from rclpy.qos import QoSProfile,DurabilityPolicy
    from rosidl_runtime_py.set_message import set_message_fields
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    from vehicle_state_interface_msgs.msg import RoutePlan,TrackedObstacles
    from morai_navigation.route_regularization import regularize_route
    from morai_navigation.lattice_road import LatticeRoad
    from morai_navigation.lattice_core import vehicle_samples
    from morai_navigation.lattice_inspection import InspectionConfig
    from morai_common.occupancy import decode_occupancy
    from morai_common.collision import collides
    library=build_library();frames=library['frames'];tree=cKDTree([f['position'][:2]for f in frames])
    original=json.loads((V/'independent_full_live_20261102_result.json').read_text())['last_messages']['route']
    route=RoutePlan();set_message_fields(route,original)
    xy=np.array([[p.pose.position.x,p.pose.position.y]for p in route.poses]);cfg=InspectionConfig(cruise_mps=50/3.6)
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),route.link_ids,cache_static_geometry=True)
    waypoint=np.argmin(np.linalg.norm(xy-[145.698974609375,1448.326416015625],axis=1));a,ca=regularize_route(xy[:waypoint+1],road,cfg);b,cb=regularize_route(xy[waypoint:],road,cfg);xy=np.vstack([a,b[1:]])
    heading=np.unwrap(np.arctan2(np.gradient(xy[:,1]),np.gradient(xy[:,0])))
    for p,pos,h in zip(route.poses,xy,heading):p.pose.position.x=float(pos[0]);p.pose.position.y=float(pos[1]);p.pose.orientation.z=math.sin(h/2);p.pose.orientation.w=math.cos(h/2)
    pose=np.r_[xy[0],heading[0],0.];goal=xy[-1];data={};events=[];last_state=None;command_accel=0.;command_velocity=0.;kind=1;desired_steer=0.;applied=0.;count=0;max_gap=0.;max_step=0.;peak=0.;stops=[];began_motion=False
    sink=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sink.bind(('127.0.0.1',0));sink.setblocking(False)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM)as probe:probe.bind(('127.0.0.1',0));status_port=probe.getsockname()[1]
    assert sink.getsockname()[1]not in(9093,9094) and status_port not in(9093,9094)
    sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);tmp=tempfile.TemporaryDirectory(prefix='recorded-mission-');log=(V/(args.name+'_nodes.log')).open('w')
    command=['ros2','launch','morai_bringup','navigation.launch.py','inspection_only:=false','follow_lattice_route:=true','lattice_enabled:=true','drive_enabled:=true','auto_start:=false','fixed_speed:=true','max_speed_kmh:=50.0','maximum_horizon_m:=100.0','horizon_time_s:=8.0','rviz:=false','camera:=false',f'status_port:={status_port}',f'command_port:={sink.getsockname()[1]}',f'global_curve_seed_path:={tmp.name}/global_seed.json',f'save_path:={tmp.name}/route.json']
    proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);rclpy.init();n=rclpy.create_node('recorded_world_fixture');latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub=n.create_publisher(RoutePlan,'/planning/route',latch);obs=n.create_publisher(TrackedObstacles,'/perception/planning_obstacles',1)
    def receive(key,msg):
        nonlocal last_state
        value=json.loads(msg.data);data[key]=value
        if key=='selection':
            state=value.get('execution_state')
            if state!=last_state:events.append(dict(elapsed_s=time.monotonic()-begin,pose=pose.tolist(),state=state,reason=value.get('selection_reason')));last_state=state
    for key,topic in [('selection','/planning/selection_status'),('controller','/navigation/controller_status'),('safety','/safety/status')]:n.create_subscription(String,topic,lambda m,k=key:receive(k,m),latch if key=='controller' else 1)
    start=n.create_client(Trigger,'/mgeo/start');stop=n.create_client(Trigger,'/mgeo/stop');begin=time.monotonic();last=begin;last_obs=0.;sent=False;started=False;request=None;last_report=0.;result={};stream=(V/(args.name+'.jsonl')).open('w');finished=False
    try:
        while time.monotonic()-begin<args.seconds:
            rclpy.spin_once(n,timeout_sec=.005);now=time.monotonic();dt=now-last;last=now;max_step=max(max_step,dt)
            if dt>.2:raise AssertionError('Fixture time step overload')
            while True:
                try:packet=sink.recv(4096)
                except BlockingIOError:break
                _,_,kind,velocity,accel,_,brake,steering=struct.unpack_from('<BBBfffff',packet,30);desired_steer=-steering;command_velocity=velocity/3.6;command_accel=accel if kind==3 else -2.5 if brake>.5 else 0.
            remaining=dt
            while remaining>1e-9:
                step=min(.02,remaining);remaining-=step
                applied+=(desired_steer-applied)*(1-math.exp(-step/max(.001,args.steering_lag)))
                acceleration=(command_accel if kind in(1,3)else np.clip(3*(command_velocity-pose[3]),-1.8,1.))
                pose[3]=max(0.,pose[3]+float(np.clip(acceleration,-1.8,1.))*step)
                pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*step;pose[2]+=pose[3]/2.7*math.tan(applied*math.radians(36.25))*step
            gap,index=tree.query(pose[:2]);max_gap=max(max_gap,float(gap));frame=frames[int(index)]
            if gap>7.:raise AssertionError('Recorded observation coverage exceeded')
            count+=1;packet=bytearray(245);packet[:11]=b'#MoraiInfo$';struct.pack_into('<I',packet,11,216);struct.pack_into('<Q',packet,27,count);struct.pack_into('<f',packet,37,pose[3]*3.6);struct.pack_into('<i',packet,41,1);struct.pack_into('<6f',packet,77,pose[0],pose[1],frame['position'][2],0.,0.,math.degrees(pose[2]));packet[-2:]=b'\r\n';sender.sendto(packet,('127.0.0.1',status_port))
            if now-last_obs>.08:
                last_obs=now;msg=TrackedObstacles();set_message_fields(msg,copy.deepcopy(frame['objects']));old=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9;clock=n.get_clock().now().nanoseconds/1e9;shift=clock-frame['source_age_s']-old
                def shifted(stamp):
                    value=stamp.sec+stamp.nanosec/1e9+shift;stamp.sec=int(value);stamp.nanosec=int((value-int(value))*1e9)
                shifted(msg.header.stamp)
                for item in msg.objects:shifted(item.last_observed_stamp)
                obs.publish(msg);objects,_=decode_occupancy(msg,clock,'mgeo_local',1,.5)
                if started:
                    if collides(pose[None,:2],pose[None,2],objects,cfg):raise AssertionError('Recorded-world body collision')
                    if not road.contains(vehicle_samples(pose[None,:2],pose[None,2],cfg,0.),pose[None,2]):raise AssertionError('Body outside permitted road')
            if not sent and now-begin>4 and pub.get_subscription_count()>=3:
                route.header.stamp=n.get_clock().now().to_msg()
                for p in route.poses:p.header=copy.deepcopy(route.header)
                pub.publish(route);sent=True
            if sent and not started and now-begin>7 and start.service_is_ready() and data.get('safety',{}).get('input_valid'):
                if request is None:request=start.call_async(Trigger.Request())
                elif request.done():
                    assert request.result().success,request.result().message;started=True
            if proc.poll()is not None:raise AssertionError('Navigation stack exited')
            if started:
                assert data.get('controller',{}).get('lattice_enabled') is True,'Fixture lattice control is disabled'
                assert data.get('safety',{}).get('reason')!='DISABLED','Fixture safety is disabled'
                if data.get('safety',{}).get('emergency_latched'):raise AssertionError('Emergency latch')
            if pose[3]>.5:began_motion=True
            c=data.get('controller',{})
            if c.get('message')=='FINISHED' or c.get('last_stop_reason')=='FINISHED':finished=True
            if began_motion and not finished and not c.get('active') and (not stops or now-begin-stops[-1]['elapsed_s']>1.):stops.append(dict(elapsed_s=now-begin,pose=pose.tolist(),reason=c.get('message')))
            if now-last_report>.2:
                last_report=now;row=dict(elapsed_s=now-begin,pose=pose.tolist(),controller=c,selection=data.get('selection'),safety=data.get('safety'),recorded_pose_distance_m=float(gap));stream.write(json.dumps(row)+'\n');stream.flush()
            peak=max(peak,pose[3]*3.6)
            if finished and pose[3]<.1:break
        assert finished and np.linalg.norm(pose[:2]-goal)<1.5,'Goal not completed'
        assert not stops,stops
        result=dict(passed=True,synthetic_recorded_world_only=True,domain=115,final_pose=pose.tolist(),peak_speed_kmh=peak,events=events,stops=stops,max_recorded_pose_distance_m=max_gap,conditioning=[ca,cb],steering_lag_s=args.steering_lag,max_loop_step_s=max_step,private_seed_path=True)
    except Exception as error:
        result=dict(passed=False,error=str(error),synthetic_recorded_world_only=True,domain=115,elapsed_s=time.monotonic()-begin,pose=pose.tolist(),events=events,stops=stops,controller=data.get('controller'),selection=data.get('selection'),safety=data.get('safety'),conditioning=[ca,cb]);raise
    finally:
        (V/(args.name+'_result.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);stream.close()
        if stop.service_is_ready():stop.call_async(Trigger.Request());rclpy.spin_once(n,timeout_sec=.1)
        os.killpg(proc.pid,signal.SIGINT)
        try:proc.wait(timeout=6)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        n.destroy_node();rclpy.shutdown();sink.close();sender.close();log.close();tmp.cleanup()

if __name__=='__main__':main()
