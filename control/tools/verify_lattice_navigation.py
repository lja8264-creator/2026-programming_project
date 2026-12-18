#!/usr/bin/env python3
"""Actual ROS planner/controller/bridge, synthetic map/state/objects, private UDP sink."""
import os,json,math,signal,socket,struct,subprocess,tempfile,time
from pathlib import Path
os.environ['ROS_DOMAIN_ID']='108';os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE']='LOCALHOST';os.environ.pop('ROS_STATIC_PEERS',None)
import rclpy
from rclpy.qos import QoSProfile,DurabilityPolicy
from geometry_msgs.msg import PoseStamped,Point
from visualization_msgs.msg import MarkerArray
from std_srvs.srv import Trigger
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,LidarObstacle,LidarObstacles,LocalPlan,VehicleControl,TrackedObstacle,TrackedObstacles


def free_port():
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]


rclpy.init();n=rclpy.create_node('lattice_navigation_probe');seen={};packets=[]
folder=tempfile.TemporaryDirectory(prefix='lattice-map-');root=Path(folder.name)
rows=[{'idx':'a','from_node_idx':'n0','to_node_idx':'n1','points':[[float(x),0.,0.] for x in range(-10,101)],'width_start':3.5,'width_end':3.5,'can_move_left_lane':True,'left_lane_change_dst_link_idx':'b'},
      {'idx':'b','can_move_right_lane':True,'right_lane_change_dst_link_idx':'a','from_node_idx':'n2','to_node_idx':'n3','points':[[float(x),3.5,0.] for x in range(-10,101)],'width_start':3.5,'width_end':3.5}]
blocked_detour=os.environ.get('MORAI_TEST_BLOCKED_DETOUR','false').lower()=='true'
return_cycle=os.environ.get('MORAI_TEST_RETURN_GLOBAL','false').lower()=='true'
assert not (blocked_detour and return_cycle),'The detour fixture prohibits direct return entry'
if blocked_detour:
    # A feasible neighbor can have a much longer goal-connected route. Its
    # finite ETA must still beat an infeasible current-lane local corridor.
    rows[1]['can_move_right_lane']=False
    corners=[(100.,3.5),(150.,3.5),(150.,-100.),(-10.,-100.),(-10.,0.)];loop=[]
    for a,b in zip(corners,corners[1:]):
        count=math.ceil(math.dist(a,b))
        loop.extend([[a[0]+(b[0]-a[0])*i/count,a[1]+(b[1]-a[1])*i/count,0.] for i in range(count)])
    loop.append([*corners[-1],0.])
    rows.append({'idx':'return_loop','from_node_idx':'n3','to_node_idx':'n0','points':loop,'width_start':3.5,'width_end':3.5})
(root/'link_set.json').write_text(json.dumps(rows));(root/'lane_boundary_set.json').write_text('[]')
(root/'node_set.json').write_text(json.dumps([{'idx':key,'point':p} for key,p in [('n0',[-10.,0.,0.]),('n1',[100.,0.,0.]),('n2',[-10.,3.5,0.]),('n3',[100.,3.5,0.])]]))
test_speed=float(os.environ.get('MORAI_TEST_SPEED','3'))
port=free_port();sink=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sink.bind(('127.0.0.1',0));sink.setblocking(False);sink_port=sink.getsockname()[1];assert sink_port!=9093
sender=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);log=tempfile.TemporaryFile(mode='w+')
proc=subprocess.Popen(['ros2','launch','morai_bringup','navigation.launch.py','rviz:=false','camera:=false','lattice_enabled:=true','drive_enabled:=true','auto_start:=true',f'max_speed_kmh:={os.environ.get("MORAI_TEST_REQUESTED_SPEED",test_speed)}',f"fixed_speed:={os.environ.get('MORAI_TEST_FIXED','false')}",f'map_path:={root}',f'status_port:={port}',f'command_port:={sink_port}',f'save_path:={root}/plan.json'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
events=[]
def store(key):
    def receive(m):
        seen[key]=m
        if key=='local':events.append((round(time.monotonic(),3),m.status))
    return receive
subs=[n.create_subscription(String,'/planning/behavior_status',store('behavior'),qos),n.create_subscription(MarkerArray,'/planning/lattice_candidates',store('candidates'),qos),n.create_subscription(CmdAndPoseVel,'/vehicle/state',store('state'),10),n.create_subscription(RoutePlan,'/planning/route',store('route'),qos),n.create_subscription(LocalPlan,'/planning/local_plan',store('local'),10),n.create_subscription(VehicleControl,'/vehicle/control_cmd',store('control'),10)]
goal_pub=n.create_publisher(PoseStamped,'/goal_pose',10);objects_pub=n.create_publisher(LidarObstacles,'/perception/lidar_obstacles',10)
tracked_pub=n.create_publisher(TrackedObstacles,'/perception/planning_obstacles',10)
subs.append(n.create_subscription(String,'/safety/status',store('safety'),10))
subs.append(n.create_subscription(String,'/planning/decision_status',store('decision'),qos))
subs.append(n.create_subscription(String,'/navigation/planner_status',store('planner_status'),qos))
mode='clear';map_id=1;counter=0;last_objects=0.;ego_x=5.;ego_y=-.49;ego_yaw=4.;return_latency=None
def feed():
    global counter,last_objects
    counter+=1;packet=bytearray(245);packet[:11]=b'#MoraiInfo$';struct.pack_into('<I',packet,11,216);struct.pack_into('<Q',packet,27,counter);struct.pack_into('<i',packet,41,map_id);struct.pack_into('<6f',packet,77,ego_x,ego_y,0.,0.,0.,ego_yaw);packet[-2:]=b'\r\n';sender.sendto(packet,('127.0.0.1',port))
    if mode=='missing' or time.monotonic()-last_objects<.1:return
    last_objects=time.monotonic();m=LidarObstacles();m.header.frame_id='base_link';ns=n.get_clock().now().nanoseconds-80000000;m.header.stamp.sec=ns//10**9;m.header.stamp.nanosec=ns%10**9;m.valid=mode!='invalid';m.status='OK' if m.valid else 'TEST INVALID'
    if mode in ('obstacle','wall','return_blocked','side_obstacle'):
        width=20. if mode=='wall' else 1.8
        shift=-3.5 if mode=='return_blocked' else 3.5 if mode=='side_obstacle' else 0.
        ob=LidarObstacle();ob.center.x=15.;ob.center.z=.95;ob.size.x=4.;ob.size.y=width;ob.size.z=1.5;ob.orientation.w=1.;ob.point_count=80
        ob.center.y=shift
        ob.support_points=[Point(x=x,y=y+shift,z=z) for x in (13.,17.) for y in (-width/2,width/2) for z in (.2,1.7)];m.objects=[ob]
    objects_pub.publish(m)
    # Fixture occupancy is known exactly. The perception adapter itself has
    # separate tests; this fixture exercises the real canonical control wiring.
    tracked=TrackedObstacles();tracked.header.stamp=m.header.stamp;tracked.header.frame_id='mgeo_local'
    tracked.map_id=map_id;tracked.valid=m.valid;tracked.status=m.status
    a=math.radians(ego_yaw);c,s=math.cos(a),math.sin(a)
    for ob in m.objects:
        item=TrackedObstacle();item.id=1;item.source_id=ob.id;item.last_observed_stamp=m.header.stamp
        item.pose.position=Point(x=ego_x+c*ob.center.x-s*ob.center.y,y=ego_y+s*ob.center.x+c*ob.center.y,z=ob.center.z)
        item.pose.orientation.z=math.sin(a/2);item.pose.orientation.w=math.cos(a/2);item.size=ob.size
        item.observed_points=[Point(x=ego_x+c*p.x-s*p.y,y=ego_y+s*p.x+c*p.y,z=p.z) for p in ob.support_points]
        item.occupied_footprint=[Point(x=ego_x+c*x-s*y,y=ego_y+s*x+c*y,z=.2) for x,y in [(13.,shift-width/2),(17.,shift-width/2),(17.,shift+width/2),(13.,shift+width/2)]]
        tracked.objects.append(item)
    tracked_pub.publish(tracked)
def spin(duration):
    end=time.monotonic()+duration
    while time.monotonic()<end:
        assert proc.poll() is None,'Launch exited'
        rclpy.spin_once(n,timeout_sec=.01)
        while True:
            try:packets.append(sink.recvfrom(4096)[0])
            except BlockingIOError:break

def wait(pred,timeout=15):
    end=time.monotonic()+timeout
    while time.monotonic()<end and not pred():spin(.04)
    assert pred(),{'states':{k:getattr(v,'status',str(v)) for k,v in seen.items() if k in ('local','control')},'plans':events[-20:]}

def call(name):
    client=n.create_client(Trigger,name);wait(client.service_is_ready);future=client.call_async(Trigger.Request());wait(future.done);response=future.result();n.destroy_client(client);return response

timer=n.create_timer(.02,feed);report=None
try:
    wait(lambda:seen.get('state') is not None and seen['state'].status==CmdAndPoseVel.VALID and 'local' in seen and 'control' in seen and 'route' in seen and 'planner_status' in seen and goal_pub.get_subscription_count()>0)
    assert all(p[32]==1 and struct.unpack_from('<f',p,33)[0]==0. for p in packets),'Only braking is allowed before a mission'
    goal=PoseStamped();goal.header.frame_id='mgeo_local';goal.header.stamp=n.get_clock().now().to_msg();goal.pose.position.x=75.;goal.pose.orientation.w=1.;goal_pub.publish(goal)
    wait(lambda:seen['local'].valid and not seen['local'].blocked and seen['control'].active and len(packets)>2)
    assert seen['local'].status=='FOLLOW'
    wait(lambda:'decision' in seen and json.loads(seen['decision'].data)['scene']=='FOLLOW_GLOBAL')
    assert json.loads(seen['decision'].data)['candidate_counts'].get('collision',0)==0
    wait(lambda:'candidates' in seen and any(m.ns=='lattice_preview' for m in seen['candidates'].markers))
    assert all(abs(m.color.r-m.color.g)<1e-6 and abs(m.color.g-m.color.b)<1e-6 for m in seen['candidates'].markers if m.ns=='lattice_preview')
    assert all(0<=struct.unpack_from('<f',p,33)[0]<=test_speed+.001 for p in packets)
    ego_y=0.;ego_yaw=0.
    if test_speed>10:
        spin(12.)
        assert max(struct.unpack_from('<f',p,33)[0] for p in packets)>test_speed-1
    wait(lambda:seen['local'].status=='FOLLOW' and seen['control'].active)
    mode='side_obstacle'
    wait(lambda:any(m.ns=='lattice_preview' and m.color.r>.8 and m.color.g<.2 for m in seen['candidates'].markers))
    wait(lambda:seen['local'].status=='FOLLOW' and seen['control'].active)
    mode='clear'
    wait(lambda:all(abs(m.color.r-m.color.g)<1e-6 for m in seen['candidates'].markers if m.ns=='lattice_preview'))
    mode='obstacle'
    wait(lambda:seen['local'].status in ('AVOID','CHANGE_LANE') and max(p.pose.position.y for p in seen['local'].poses)>3.)
    wait(lambda:any(m.ns=='lattice' for m in seen['candidates'].markers))
    wait(lambda:sum(m.ns=='lattice' and m.color.b>.9 and m.color.r<.2 for m in seen['candidates'].markers)==1)
    avoidance_offset=max(p.pose.position.y for p in seen['local'].poses)
    wait(lambda:seen['control'].active,timeout=3.)
    wait(lambda:json.loads(seen['decision'].data)['scene']=='AVOID_OBSTACLE')
    if blocked_detour:
        wait(lambda:'behavior' in seen and json.loads(seen['behavior'].data)['reason']=='Current lane blocked; choose goal-connected alternative')
        metrics={c['lane']:c for c in json.loads(seen['behavior'].data)['candidates']}
        assert not metrics['a']['eligible'] and metrics['b']['eta_s']>metrics['a']['eta_s']
    assert call('/mgeo/stop').success
    ego_x=30.;ego_y=3.5;mode='return_blocked'
    wait(lambda:'behavior' in seen and json.loads(seen['behavior'].data)['mode']=='KEEP_NEW_LANE')
    wait(lambda:seen['local'].valid and not seen['local'].blocked and seen['local'].poses[0].pose.position.x>25.)
    assert all(abs(p.pose.position.y-3.5)<.2 for p in seen['local'].poses[:30])
    if return_cycle:
        cleared_at=time.monotonic();mode='clear'
        wait(lambda:json.loads(seen['behavior'].data)['mode']=='RETURNING')
        return_latency=time.monotonic()-cleared_at
        assert return_latency<1.5,return_latency
        wait(lambda:seen['local'].valid and not seen['local'].blocked and seen['local'].status=='RETURN_GLOBAL')
        wait(lambda:json.loads(seen['decision'].data)['scene']=='RETURN_GLOBAL')
        wait(lambda:sum(m.ns=='lattice' and m.color.b>.9 and m.color.r<.2 for m in seen['candidates'].markers)==1)
        assert call('/mgeo/start').success
        assert call('/mgeo/stop').success
        ego_x=50.;ego_y=0.
        wait(lambda:json.loads(seen['behavior'].data)['reason']=='Global path rejoined; follow original mission')
        wait(lambda:seen['local'].valid and not seen['local'].blocked and seen['local'].poses[0].pose.position.x>45.)
        assert all(abs(p.pose.position.y)<.2 for p in seen['local'].poses[:30])
    assert call('/mgeo/start').success
    mode='wall'
    wait(lambda:seen['local'].blocked and 'BLOCKED' in seen['local'].status and not seen['control'].active)
    wait(lambda:any(p[32]==1 for p in packets));assert seen['control'].stop
    spin(.2)
    old_stamp=seen['route'].header.stamp
    goal.header.stamp=n.get_clock().now().to_msg();goal.pose.position.x=80.;goal_pub.publish(goal)
    wait(lambda:seen['route'].header.stamp!=old_stamp and len(seen['route'].poses)>0)
    wait(lambda:seen['local'].blocked and not seen['control'].active)
    mode='clear';wait(lambda:seen['local'].valid and not seen['local'].blocked)
    wait(lambda:seen['control'].active,timeout=2.)
    mode='invalid';wait(lambda:not seen['local'].valid and not seen['control'].active)
    assert not call('/mgeo/start').success
    mode='clear';wait(lambda:seen['local'].valid and not seen['local'].blocked)
    assert call('/mgeo/start').success
    mode='missing';wait(lambda:'stale' in seen['local'].status and not seen['control'].active)
    assert seen['control'].stop
    mode='clear';wait(lambda:seen['control'].active,timeout=2.)
    mode='missing';wait(lambda:not seen['control'].active);spin(1.7)
    mode='clear';wait(lambda:seen['local'].valid);spin(.4)
    assert not seen['control'].active,'Long outage must cancel recovery'
    map_id=2;wait(lambda:'route' in seen and not seen['route'].poses)
    assert not seen['control'].active
    assert all(0<=struct.unpack_from('<f',p,33)[0]<=test_speed+.001 for p in packets)
    report={'domain':108,'test_speed_kmh':test_speed,'requested_launch_speed':os.environ.get('MORAI_TEST_REQUESTED_SPEED',str(test_speed)),'one_blue_selected_path':True,'synthetic_inputs_only':True,'clear_lane_edge_uses_normal_global_route':True,'dijkstra_route_connected':True,'lattice_follow_then_avoid':True,'avoidance_lateral_offset_m':avoidance_offset,'wall_blocks_and_stops':True,'invalid_or_missing_perception_stops':True,'no_global_path_fallback_when_blocked':True,'automatic_resume_when_safe_path_reappears':True,'short_data_hold_revalidates_then_resumes':True,'long_outage_latches_stop':True,'clear_candidates_gray':True,'stopped_goal_replacement_supported':True,'lane_change_completion_keeps_new_reference':True,'map_change_clears_route':True,'udp_sink_packets':len(packets),'no_simulator_commands':True}
finally:
    proc.send_signal(signal.SIGINT)
    try:proc.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=5)
    timer.cancel();n.destroy_node();rclpy.shutdown();sender.close();sink.close();log.seek(0);output=log.read();log.close();folder.cleanup()
    ws=Path(__file__).resolve().parents[1];(ws/'verification/lattice_navigation_test.log').write_text(output)
    if report is None:print(output[-12000:])
    assert proc.returncode==0 and 'Traceback' not in output,output[-12000:]
if report is not None:
    report['blocked_longer_detour_selected']=blocked_detour
    report['global_return_cycle_verified']=return_cycle
    report['global_return_latency_s']=return_latency
    report['motion_decisions_verified']=True
    report['side_preview_collision_red_without_stopping_clear_global_path']=True
    (ws/'verification/lattice_navigation_test.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
