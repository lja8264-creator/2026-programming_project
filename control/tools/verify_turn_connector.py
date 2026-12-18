#!/usr/bin/env python3
"""Real ROS nodes on domain 117 + private UDP vehicle; never MORAI ports."""
import os
os.environ['ROS_DOMAIN_ID']='117';os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE']='LOCALHOST';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ.pop('ROS_STATIC_PEERS',None)
import json,math,signal,socket,struct,subprocess,tempfile,time,sys
from pathlib import Path
import numpy as np
import rclpy
from rclpy.qos import QoSProfile,DurabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from geometry_msgs.msg import PoseStamped
from vehicle_state_interface_msgs.msg import TrackedObstacles,CmdAndPoseVel
from morai_navigation.planner_core import Planner
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.lattice_core import vehicle_samples,projection


def main():
    root=Path(__file__).resolve().parents[1];folder=root/'src/morai_navigation/maps/katri'
    in_turn='--start-in-turn' in sys.argv
    pose=np.array([139.73245239257812,1604.7442626953125,math.radians(75.72),0.]) if in_turn else np.array([139.95932,1575.12195,math.radians(93.53),0.])
    required_progress=30. if in_turn else 60.
    goal=[144.2198486328125,1455.68408203125,1.5872689612430615]
    ref,ids=Planner(folder/'link_set.json').route(pose[:3],goal,lane_change_penalty_m=16.6666666667)
    road=LatticeRoad(json.loads((folder/'link_set.json').read_text()),ids);cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    sink=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sink.bind(('127.0.0.1',0));sink.setblocking(False)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:s.bind(('127.0.0.1',0));status_port=s.getsockname()[1]
    assert sink.getsockname()[1]!=9093 and status_port!=9094
    sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);temp=tempfile.TemporaryDirectory(prefix='turn-connector-test-')
    log=(root/('verification/turn_entry_integration.log' if in_turn else 'verification/turn_connector_integration.log')).open('w')
    cmd=['ros2','launch','morai_bringup','navigation.launch.py','follow_lattice_route:=true','lattice_enabled:=true',
         'drive_enabled:=true','auto_start:=true','fixed_speed:=false','camera:=false','rviz:=false',f'map_path:={folder}',
         f'status_port:={status_port}',f'command_port:={sink.getsockname()[1]}',f'save_path:={temp.name}/route.json']
    proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    rclpy.init();n=rclpy.create_node('turn_fixture');data={};latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    for key,topic in [('controller','/navigation/controller_status'),('decision','/planning/decision_status'),('safety','/safety/status')]:
        n.create_subscription(String,topic,lambda m,k=key:data.update({k:json.loads(m.data)}),latch if key!='safety' else 1)
    n.create_subscription(CmdAndPoseVel,'/vehicle/state',lambda m:data.update(state_stamp=m.header.stamp),1)
    goal_pub=n.create_publisher(PoseStamped,'/goal_pose',1);obs_pub=n.create_publisher(TrackedObstacles,'/perception/planning_obstacles',1)
    stop=n.create_client(Trigger,'/mgeo/stop');start=last=time.monotonic();last_obs=0.;target=0.;steer=0.;counter=0
    goal_sent=False;progress=0.;seen_connector=False;moving=False;packets=0;peak_speed=0.;halt_packets=0
    try:
        while time.monotonic()-start<40.:
            rclpy.spin_once(n,timeout_sec=.01);now=time.monotonic();dt=min(.1,now-last);last=now
            while True:
                try:p=sink.recv(4096)
                except BlockingIOError:break
                _,_,kind,velocity,_,_,_,angle=struct.unpack_from('<BBBfffff',p,30);target=velocity/3.6 if kind==2 else 0.;steer=-angle;packets+=1
                if progress>2. and target<=0.:halt_packets+=1
                moving|=target>0.;peak_speed=max(peak_speed,velocity)
            pose[3]+=np.clip(target-pose[3],-3*dt,dt);pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*dt
            pose[2]+=pose[3]/2.7*math.tan(steer*math.radians(36.25))*dt
            assert road.contains(vehicle_samples(pose[None,:2],pose[None,2],cfg),pose[None,2]),('Body outside road',pose,progress,steer,target,data)
            progress,_,_,_=projection(ref,pose,progress,forward_window=12.)
            counter+=1;p=bytearray(245);p[:11]=b'#MoraiInfo$';struct.pack_into('<I',p,11,216);struct.pack_into('<Q',p,27,counter)
            struct.pack_into('<f',p,37,pose[3]*3.6);struct.pack_into('<i',p,41,1);struct.pack_into('<6f',p,77,pose[0],pose[1],0.,0.,0.,math.degrees(pose[2]));p[-2:]=b'\r\n';sender.sendto(p,('127.0.0.1',status_port))
            if now-last_obs>.08:
                last_obs=now;m=TrackedObstacles();m.header.frame_id='mgeo_local';m.header.stamp=n.get_clock().now().to_msg();m.map_id=1;m.valid=True;obs_pub.publish(m)
            state_stamp=data.get('state_stamp');state_age=n.get_clock().now().nanoseconds/1e9-(state_stamp.sec+state_stamp.nanosec/1e9) if state_stamp else 99.
            if not goal_sent and now-start>4. and state_age<.1 and goal_pub.get_subscription_count():
                m=PoseStamped();m.header.frame_id='mgeo_local';m.header.stamp=n.get_clock().now().to_msg();m.pose.position.x=goal[0];m.pose.position.y=goal[1];m.pose.orientation.z=math.sin(goal[2]/2);m.pose.orientation.w=math.cos(goal[2]/2);goal_pub.publish(m);goal_sent=True
            seen_connector|=bool(data.get('decision',{}).get('turn_connector'))
            assert proc.poll() is None,'Launch stopped';assert not data.get('safety',{}).get('emergency_latched'),data
            if progress>required_progress:break
        assert progress>required_progress and seen_connector and moving,(pose,progress,data)
        assert halt_packets==0,('Unnecessary zero command',halt_packets,data)
        assert stop.service_is_ready();f=stop.call_async(Trigger.Request());end=time.monotonic()+2.
        while not f.done() and time.monotonic()<end:rclpy.spin_once(n,timeout_sec=.02)
        assert f.done() and f.result().success
        report=dict(passed=True,synthetic_vehicle_only=True,domain=117,private_udp_port=sink.getsockname()[1],
                    seen_turn_connector=True,start_inside_turn=in_turn,progress_m=progress,peak_speed_kmh=peak_speed,halt_packets=halt_packets,
                    body_inside_mapped_road=True,final_pose=pose.tolist(),packets=packets)
        (root/('verification/turn_entry_integration.json' if in_turn else 'verification/turn_connector_integration.json')).write_text(json.dumps(report,indent=2));print(json.dumps(report))
    finally:
        n.destroy_node();rclpy.shutdown();sender.close();sink.close();proc.send_signal(signal.SIGINT)
        try:proc.wait(timeout=6.)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5.)
        temp.cleanup();log.close()

if __name__=='__main__':main()
