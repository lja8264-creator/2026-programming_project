#!/usr/bin/env python3
"""Stage 1 ROS graph, manual state changes and occupancy scenarios; zero commands."""
import json,math,os,signal,socket,struct,subprocess,tempfile,time
from pathlib import Path
os.environ['ROS_DOMAIN_ID']='111';os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE']='LOCALHOST';os.environ.pop('ROS_STATIC_PEERS',None)
import rclpy
from rclpy.qos import QoSProfile,DurabilityPolicy
from geometry_msgs.msg import Point,PoseStamped
from nav_msgs.msg import Path as RosPath
from std_msgs.msg import String
from std_srvs.srv import Trigger
from visualization_msgs.msg import MarkerArray,Marker
from vehicle_state_interface_msgs.msg import TrackedObstacle,TrackedObstacles,RoutePlan


def free_port():
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
        probe.bind(('127.0.0.1',0));return probe.getsockname()[1]


def main():
    folder=tempfile.TemporaryDirectory(prefix='lattice-stage1-map-');root=Path(folder.name)
    rows=[];nodes=[]
    for group in ('h','v'):
        for number,shift in enumerate((0.,5.,-5.)):
            key=group+str(number);start=key+'0';end=key+'1'
            points=[[float(x),shift,0.] for x in range(-10,121)] if group=='h' else [[150.+shift,float(x),0.] for x in range(-10,121)]
            row=dict(idx=key,from_node_idx=start,to_node_idx=end,points=points,width_start=5.,width_end=5.)
            if number==0:row.update(can_move_left_lane=True,left_lane_change_dst_link_idx=group+'1',can_move_right_lane=True,right_lane_change_dst_link_idx=group+'2')
            rows.append(row);nodes.extend([dict(idx=start,point=points[0]),dict(idx=end,point=points[-1])])
    (root/'link_set.json').write_text(json.dumps(rows));(root/'node_set.json').write_text(json.dumps(nodes));(root/'lane_boundary_set.json').write_text('[]')
    status_port=free_port();sink=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sink.bind(('127.0.0.1',0));sink.setblocking(False)
    command_port=sink.getsockname()[1];assert command_port!=9093
    sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);log=tempfile.TemporaryFile(mode='w+')
    proc=subprocess.Popen(['ros2','launch','morai_bringup','navigation.launch.py','inspection_only:=true','rviz:=false','camera:=false',
                           f'map_path:={root}',f'status_port:={status_port}',f'command_port:={command_port}',f'save_path:={root}/plan.json'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    rclpy.init();node=rclpy.create_node('lattice_stage1_verifier');seen={};q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
    def receive(key):return lambda msg:seen.__setitem__(key,json.loads(msg.data) if key=='status' else msg)
    subs=[node.create_subscription(kind,topic,receive(key),q) for kind,topic,key in
          [(String,'/planning/decision_status','status'),(MarkerArray,'/planning/lattice_candidates','markers'),
           (RosPath,'/planning/lattice_selected','selected'),(RosPath,'/planning/lattice_reference','reference')]]
    subs.append(node.create_subscription(RosPath,'/mgeo/planned_path',receive('global_path'),q))
    goal_pub=node.create_publisher(PoseStamped,'/goal_pose',1)
    occupancy=node.create_publisher(TrackedObstacles,'/perception/planning_obstacles',10)
    route_pub=node.create_publisher(RoutePlan,'/planning/route',q)
    ego=[5.,0.,0.,0.];mode='clear';counter=0;last_scan=0.;send_state=True;command_packets=[]
    def feed():
        nonlocal counter,last_scan
        if send_state:
            counter+=1;packet=bytearray(245);packet[:11]=b'#MoraiInfo$';struct.pack_into('<I',packet,11,216)
            struct.pack_into('<Q',packet,27,counter);struct.pack_into('<f',packet,37,ego[3]*3.6);struct.pack_into('<i',packet,41,1)
            struct.pack_into('<6f',packet,77,ego[0],ego[1],0.,0.,0.,math.degrees(ego[2]));packet[-2:]=b'\r\n';sender.sendto(packet,('127.0.0.1',status_port))
        if mode=='missing' or time.monotonic()-last_scan<.1:return
        last_scan=time.monotonic();message=TrackedObstacles();message.header.frame_id='mgeo_local'
        message.header.stamp=node.get_clock().now().to_msg();message.map_id=1;message.valid=mode!='invalid';message.status='OK'
        if mode=='wrong_frame':message.header.frame_id='base_link'
        locations={'center':[(20.,0.,1.8)],'left':[(20.,3.5,1.8)],'right':[(20.,-3.5,1.8)],
                   'multiple':[(20.,0.,1.8),(20.,3.5,1.8)],'wall':[(20.,0.,40.)],'outside':[(20.,20.,1.8)],
                   'rear_overlap':[(-2.,0.,.5)],'front_overlap':[(4.2,0.,1.8)]}.get(mode,[])
        c,s=math.cos(ego[2]),math.sin(ego[2])
        for ident,(x,y,width) in enumerate(locations,1):
            item=TrackedObstacle();item.id=ident;item.source_id=ident;item.last_observed_stamp=message.header.stamp
            item.pose.position=Point(x=ego[0]+c*x-s*y,y=ego[1]+s*x+c*y,z=1.)
            item.pose.orientation.z=math.sin(ego[2]/2);item.pose.orientation.w=math.cos(ego[2]/2)
            item.size.x=4.;item.size.y=width;item.size.z=1.5
            item.occupied_footprint=[Point(x=ego[0]+c*a-s*b,y=ego[1]+s*a+c*b,z=.25) for a,b in [(x-2,y-width/2),(x+2,y-width/2),(x+2,y+width/2),(x-2,y+width/2)]]
            item.observed_points=list(item.occupied_footprint);message.objects.append(item)
        occupancy.publish(message)
    def spin(duration):
        end=time.monotonic()+duration
        while time.monotonic()<end:
            assert proc.poll() is None,'Launch terminated'
            rclpy.spin_once(node,timeout_sec=.01)
            while True:
                try:command_packets.append(sink.recvfrom(4096)[0])
                except BlockingIOError:break
    def wait(predicate,timeout=10.):
        end=time.monotonic()+timeout
        while time.monotonic()<end and not predicate():spin(.04)
        assert predicate(),seen.get('status')
    def no_controls():
        assert not command_packets
        for topic in ('/vehicle/control_cmd','/planning/local_plan','/safety/safe_control_cmd'):
            assert node.count_publishers(topic)==0,topic
        assert not {'path_tracker','vehicle_command_bridge','lattice_planner'}&set(node.get_node_names())
    timer=node.create_timer(.02,feed);report=None
    try:
        wait(lambda:'status' in seen and seen['status']['yellow_count']==7)
        assert seen['status']['reference_source']=='MAP_LOCAL' and seen['status']['selected_index']==3
        no_controls()
        ego[:]=[15.,0.,0.,3.]
        wait(lambda:'reference' in seen and seen['reference'].poses and abs(seen['reference'].poses[0].pose.position.x-15.)<.01)
        ego[:]=[150.,20.,math.pi/2,0.]
        wait(lambda:seen['status']['yellow_count']==7 and seen['reference'].poses and abs(seen['reference'].poses[0].pose.position.y-20.)<.01)
        wait(lambda:all(abs(m.points[0].x-150.)<.01 and abs(m.points[0].y-20.)<.01 for m in seen['markers'].markers if m.ns=='lattice_candidates'))
        assert seen['markers'].markers[0].action==Marker.DELETEALL
        for scenario in ('center','left','right','multiple','wall','outside','clear'):
            mode=scenario
            if scenario=='wall':wait(lambda:seen['status']['status']=='NO_SAFE_PATH' and seen['status']['red_count']==7)
            elif scenario in ('outside','clear'):wait(lambda:seen['status']['yellow_count']==7 and seen['status']['selected_index']==3)
            elif scenario in ('left','right'):wait(lambda:seen['status']['blue_count']==0 and seen['status']['red_count']>0 and seen['status']['selected_index']==3)
            else:wait(lambda:seen['status']['blue_count']>0 and seen['status']['candidates'][3]['state']=='RED' and seen['status']['selected_index']!=3)
            no_controls()
        mode='invalid';wait(lambda:not seen['status']['input_valid'] and seen['status']['total_count']==0)
        mode='wrong_frame';wait(lambda:seen['status']['status']=='INPUT_UNAVAILABLE' and 'frame' in seen['status']['selection_reason'])
        mode='clear';wait(lambda:seen['status']['yellow_count']==7)
        mode='missing';wait(lambda:seen['status']['status']=='INPUT_UNAVAILABLE' and seen['status']['selected_index'] is None)
        wait(lambda:not seen['selected'].poses)
        mode='clear';ego[:]=[5.,0.,0.,0.];wait(lambda:seen['status']['yellow_count']==7)
        wait(lambda:seen['reference'].poses and abs(seen['reference'].poses[0].pose.position.x-5.)<.01)
        mode='rear_overlap'
        wait(lambda:seen['status'].get('current_occupancy_warning') and seen['status']['yellow_count']==7)
        assert seen['status']['current_occupancy_obstacle_ids']==[1]
        assert all(not p['blocking_obstacle_ids'] for p in seen['status']['candidates']);no_controls()
        mode='front_overlap'
        wait(lambda:seen['status'].get('current_occupancy_warning') and seen['status']['red_count']==7)
        no_controls()
        mode='clear';wait(lambda:seen['status']['yellow_count']==7 and not seen['status'].get('current_occupancy_warning'))
        wait(lambda:goal_pub.get_subscription_count()>0)
        goal=PoseStamped();goal.header.frame_id='mgeo_local';goal.header.stamp=node.get_clock().now().to_msg()
        goal.pose.position.x=80.;goal.pose.orientation.w=1.;goal_pub.publish(goal)
        wait(lambda:'global_path' in seen and len(seen['global_path'].poses)>=5 and abs(seen['global_path'].poses[-1].pose.position.x-80.)<.01)
        wait(lambda:seen['status']['reference_source']=='GLOBAL_PATH')
        no_controls()
        # Use the user's valid goal reference, but ignore a foreign frame.
        assert route_pub.get_subscription_count()>0
        external=RoutePlan();external.header.frame_id='unrelated_frame';external.map_id=99
        for i in range(5):
            p=PoseStamped();p.pose.position.x=500.+i;p.pose.orientation.w=1.;external.poses.append(p)
        route_pub.publish(external);spin(.3)
        assert seen['status']['reference_source']=='MAP_LOCAL' and seen['status']['yellow_count']==7
        ego[:]=[150.,20.,math.pi/2,0.]
        wait(lambda:seen['status']['reference_source']=='MAP_LOCAL' and seen['status']['yellow_count']==7)
        mode='center'
        wait(lambda:seen['status']['blue_count']==1 and seen['status']['candidates'][3]['state']=='RED')
        mode='clear';wait(lambda:seen['status']['yellow_count']==7)
        no_controls()
        send_state=False;wait(lambda:seen['status']['total_count']==0 and not seen['status']['input_valid'])
        wait(lambda:len(seen['markers'].markers)==1 and not seen['selected'].poses)
        no_controls()
        report=dict(domain=111,stage=1,map_reference_without_goal=True,off_global_route_does_not_block_local_paths=True,stationary_candidates=True,
                    manual_translation_and_rotation=True,central_side_multiple_and_removed_obstacles=True,
                    yellow_red_blue_and_no_safe_path=True,global_path_drives_candidate_reference=True,goal_path_preview_without_control=True,
                    rear_overlap_not_a_global_veto=True,new_front_intrusion_still_blocks=True,current_warning_separate=True,
                    stale_invalid_and_wrong_frame_rejected=True,old_markers_deleted=True,
                    zero_command_publishers=True,zero_command_udp_packets=True,synthetic_inputs_only=True)
    finally:
        timer.cancel();node.destroy_node();rclpy.shutdown();sender.close();sink.close()
        proc.send_signal(signal.SIGINT)
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5)
        log.seek(0);output=log.read();log.close();folder.cleanup()
        dest=Path(__file__).resolve().parents[1]/'verification';dest.mkdir(exist_ok=True)
        (dest/'lattice_stage1_integration.log').write_text(output)
        if report is None:print(output[-10000:])
        assert proc.returncode==0 and 'Traceback' not in output,output[-10000:]
    (dest/'lattice_stage1_integration.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
