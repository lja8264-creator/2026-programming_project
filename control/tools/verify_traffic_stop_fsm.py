#!/usr/bin/env python3
"""Private ROS/UDP kinematic stop-line test. NEVER uses MORAI control ports."""
import json,math,os,signal,socket,struct,subprocess,tempfile,time
from pathlib import Path


def main():
    os.environ['ROS_DOMAIN_ID']='192';os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE']='LOCALHOST'
    os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
    os.environ.pop('ROS_STATIC_PEERS',None)
    import numpy as np,rclpy
    from rclpy.qos import QoSProfile,DurabilityPolicy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String
    from vehicle_state_interface_msgs.msg import TrackedObstacles,VehicleControl,CmdAndPoseVel,RoutePlan
    from morai_navigation.traffic_signal_projection import CameraCalibration
    root=Path(__file__).resolve().parents[1]
    sink=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sink.bind(('127.0.0.1',0));sink.setblocking(False)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM)as probe:
        probe.bind(('127.0.0.1',0));status_port=probe.getsockname()[1]
    assert sink.getsockname()[1]not in(9092,9093,9094)and status_port not in(9092,9093,9094)
    sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    folder=tempfile.TemporaryDirectory(prefix='traffic-fsm-private-');mapdir=Path(folder.name)
    nodes=[];links=[]
    for key,y,left,right in [('a',0.,'b','c'),('b',3.5,None,'a'),('c',-3.5,'a',None)]:
        for suffix,x in [('0',-20.),('stop',50.),('1',200.)]:
            nodes.append(dict(idx=key+suffix,point=[x,y,0.],on_stop_line=suffix=='stop'))
        for part,start,end,source,dest in [('in',-20,50,'0','stop'),('cross',50,200,'stop','1')]:
            links.append(dict(idx=key+part,from_node_idx=key+source,to_node_idx=key+dest,
                points=[[float(x),y,0.]for x in range(start,end+1)],width_start=3.5,width_end=3.5,
                can_move_left_lane=bool(left),left_lane_change_dst_link_idx=(left+part if left else None),
                can_move_right_lane=bool(right),right_lane_change_dst_link_idx=(right+part if right else None),related_signal='straight'))
    lights=[dict(idx='signal',type='car',point=[60.,0.,4.],link_id_list=['across','bcross','ccross'])]
    for name,data in [('link',links),('node',nodes),('lane_boundary',[]),('traffic_light',lights)]:
        (mapdir/(name+'_set.json')).write_text(json.dumps(data))
    log=(root/'verification/traffic_fsm_private_nodes_20261102.log').open('w')
    command=['ros2','launch','morai_bringup','navigation.launch.py','inspection_only:=false',
        'follow_lattice_route:=true','lattice_enabled:=true','drive_enabled:=true','auto_start:=true',
        'traffic_light_fsm:=true','fixed_speed:=true','max_speed_kmh:=50.0','camera:=false','rviz:=false',
        f'map_path:={mapdir}',f'status_port:={status_port}',f'command_port:={sink.getsockname()[1]}',
        f'global_curve_seed_path:={mapdir}/seed.json',f'save_path:={mapdir}/route.json']
    proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    rclpy.init();n=rclpy.create_node('traffic_fsm_private_fixture');data={};states=[]
    latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    for key,topic in [('safety','/safety/status'),('controller','/navigation/controller_status'),('fsm','/behavior/traffic_light_constraint')]:
        def callback(msg,k=key):
            d=json.loads(msg.data);data[k]=d
            if k=='fsm'and(not states or states[-1]!=d.get('state')):states.append(d.get('state'))
        n.create_subscription(String,topic,callback,latch if key=='controller'else 1)
    n.create_subscription(Odometry,'/localization/kinematic_state',lambda m:data.update(odom=m),10)
    n.create_subscription(VehicleControl,'/vehicle/control_cmd',lambda m:data.update(command=dict(active=m.active,stop=m.stop,speed=m.target_speed_mps)),1)
    n.create_subscription(CmdAndPoseVel,'/vehicle/state',lambda m:data.update(state_stamp=m.header.stamp),10)
    n.create_subscription(RoutePlan,'/planning/route',lambda m:data.update(route_ready=bool(m.poses)),latch)
    goal_pub=n.create_publisher(PoseStamped,'/goal_pose',1)
    obstacle_pub=n.create_publisher(TrackedObstacles,'/perception/planning_obstacles',1)
    vision_pub=n.create_publisher(String,'/camera/traffic_detections',1)
    pose=np.zeros(4);requested=0.;command_accel=0.;command_kind=1;steer=0.;counter=0;last=time.monotonic();begin=last
    last_inputs=0.;sent=False;last_goal=0.;red=True;stop_at=None;stopped_x=None;resumed=False;calibration=CameraCalibration()
    max_red_bumper=0.;samples=[]
    try:
        while time.monotonic()-begin<65.:
            time.sleep(max(0.,.01-(time.monotonic()-last)))
            rclpy.spin_once(n,timeout_sec=.001);now=time.monotonic();dt=min(.05,now-last);last=now
            while True:
                try:packet=sink.recv(4096)
                except BlockingIOError:break
                _,_,kind,velocity,accel,_,brake,angle=struct.unpack_from('<BBBfffff',packet,30)
                command_kind=kind;command_accel=accel;requested=velocity/3.6
                steer=-angle
            # MORAI type3 is acceleration held until the next packet, not a
            # single velocity increment scaled by this fixture's polling dt.
            if command_kind==3:pose[3]=max(0.,pose[3]+np.clip(command_accel,-2.,1.)*dt)
            else:pose[3]+=np.clip((requested if command_kind==2 else 0.)-pose[3],-2*dt,dt)
            pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*dt
            pose[2]+=pose[3]/2.7*math.tan(steer*math.radians(36.25))*dt
            counter+=1;packet=bytearray(245);packet[:11]=b'#MoraiInfo$';struct.pack_into('<I',packet,11,216)
            struct.pack_into('<Q',packet,27,counter);struct.pack_into('<f',packet,37,pose[3]*3.6);struct.pack_into('<i',packet,41,1)
            struct.pack_into('<6f',packet,77,pose[0],pose[1],0.,0.,0.,math.degrees(pose[2]));packet[-2:]=b'\r\n'
            sender.sendto(packet,('127.0.0.1',status_port))
            if now-last_inputs>.06:
                last_inputs=now;msg=TrackedObstacles();msg.header.frame_id='mgeo_local';msg.header.stamp=n.get_clock().now().to_msg();msg.map_id=1;msg.valid=True;obstacle_pub.publish(msg)
                odom=data.get('odom')
                if odom is not None:
                    p=odom.pose.pose.position;q=odom.pose.pose.orientation
                    uv=calibration.project([60.,0.,4.],np.array([p.x,p.y,p.z]),[q.x,q.y,q.z,q.w])
                    detections=[]if uv is None else [dict(class_id=0 if red else 2,name='red'if red else'green',confidence=.99,xyxy=[float(uv[0]-8),float(uv[1]-4),float(uv[0]+8),float(uv[1]+4)])]
                    value=dict(stamp=dict(sec=odom.header.stamp.sec,nanosec=odom.header.stamp.nanosec),frame_id='camera_link',width=640,height=480,detections=detections)
                    vision_pub.publish(String(data=json.dumps(value)))
            ss=data.get('state_stamp');state_age=(n.get_clock().now().nanoseconds/1e9-(ss.sec+ss.nanosec/1e9))if ss else 99.
            if (not data.get('route_ready') and now-begin>4. and now-last_goal>1.
                    and state_age<.1 and goal_pub.get_subscription_count()):
                goal=PoseStamped();goal.header.frame_id='mgeo_local';goal.header.stamp=n.get_clock().now().to_msg();goal.pose.position.x=130.;goal.pose.orientation.w=1.
                goal_pub.publish(goal);sent=True;last_goal=now
            assert proc.poll()is None,'Launch failed'
            assert not data.get('safety',{}).get('emergency_latched'),data.get('safety')
            if red:
                max_red_bumper=max(max_red_bumper,float(pose[0]+3.5))
                assert pose[0]+3.5<50.,('Crossed stop line on red',pose,data.get('fsm'))
                if pose[0]>40. and pose[3]<.03 and data.get('fsm',{}).get('state')=='STOPPED_RED':
                    if stop_at is None:stop_at=now;stopped_x=float(pose[0])
                    if now-stop_at>1.:
                        assert data.get('controller',{}).get('active'),'Traffic stop disengaged mission'
                        red=False
            elif pose[0]>55. and pose[3]>.5:
                resumed=True;break
            elif stop_at is not None and now-stop_at>8. and pose[3]<.03:
                break
            if len(samples)==0 or now-samples[-1]['t']>.2:samples.append(dict(t=now,x=float(pose[0]),speed=float(pose[3]),red=red))
        diagnostic={key:value for key,value in data.items()if key not in('odom','state_stamp')}
        (root/'verification/traffic_fsm_private_last_snapshot_20261102.json').write_text(json.dumps(diagnostic,indent=2))
        assert stopped_x is not None and resumed,(pose,diagnostic)
        assert .4<=50.-stopped_x-3.5<=1.8,stopped_x
        assert 'STOPPED_RED'in states and 'PROCEED'in states and 'CROSSING'in states,states
        result=dict(passed=True,synthetic_vehicle_and_vision_only=True,ros_domain=192,private_command_port=sink.getsockname()[1],
            cruise_kmh=50.,stop_line_x=50.,stopped_reference_x=stopped_x,bumper_gap_m=50.-stopped_x-3.5,
            max_red_bumper_x=max_red_bumper,green_resumed=resumed,states=states,final_pose=pose.tolist())
        (root/'verification/traffic_fsm_private_result_20261102.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    finally:
        n.destroy_node();rclpy.shutdown();sender.close();sink.close();proc.send_signal(signal.SIGINT)
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5)
        log.close();folder.cleanup()

if __name__=='__main__':main()
