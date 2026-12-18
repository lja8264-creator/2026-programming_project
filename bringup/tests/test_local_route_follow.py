"""Global-referenced local tracking, commitment, return and stop regressions."""
import copy,math
import numpy as np
import pytest,rclpy
from geometry_msgs.msg import PoseStamped
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,TrackedObstacles
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_route_planner import LatticeRoutePlanner
from morai_navigation.follower_core import Follower
from morai_common.collision import collides


class Road:
    def contains(self,p,y):return bool((abs(p[:,:,1])<7.).all())


def setup():
    ref=np.c_[np.arange(0.,200.,.25),np.zeros(800)];cfg=InspectionConfig()
    return ref,cfg,LocalRouteSelector(ref,Road(),cfg)


def obstacle():return dict(id=1,center=np.array([25.,0.,1.]),size=np.array([4.,1.8,1.5]),yaw=0.)


def update(e,pose,obs,t):
    r=inspect_candidates(pose,obs,e.cfg,e.reference,reference_source='GLOBAL_PATH')
    return r,e.update(r,np.array(pose,float),obs,t,t)


def test_free_global_center_stays_yellow_and_side_obstacle_does_not_force_change():
    ref,cfg,e=setup();o=obstacle();o['center'][1]=4.
    r,x=update(e,[0.,0.,0.,3.],[o],0.)
    assert x['state']=='FOLLOW_GLOBAL' and x['path']['offset']==0.
    assert r['paths'][3]['state']=='BLUE' and sum(p['state']=='BLUE' for p in r['paths'])==1


def test_selected_blue_is_exact_executable_path_and_world_curve_survives_new_samples():
    ref,cfg,e=setup();obs=[obstacle()];r,x=update(e,[0.,0.,0.,3.],obs,0.)
    assert x['state']=='FOLLOW_LOCAL' and r['paths'][r['selected_index']]['state']=='BLUE'
    assert np.array_equal(x['path']['xy'],r['paths'][r['selected_index']]['xy'])
    first=x['path']['xy'].copy();i=int(np.argmin(abs(first[:,0]-8.)))
    pose=np.r_[first[i],x['path']['yaw'][i],4.]
    r,x=update(e,pose,[],1.)
    assert x['path'].get('retained') and x['state']=='FOLLOW_LOCAL'
    assert np.linalg.norm(first-x['path']['xy'][0],axis=1).min()<1e-7


def test_all_red_stops_and_does_not_publish_a_fictitious_blue():
    ref,cfg,e=setup();o=obstacle();o['size'][1]=40.
    r,x=update(e,[0.,0.,0.,3.],[o],0.)
    assert x['path'] is None and x['speed_mps']==0. and x['reason']=='ALL_CANDIDATES_OBSTRUCTED'
    assert all(p['state']=='RED' for p in r['paths'])


def test_safe_committed_blue_survives_when_all_freshly_restarted_curves_are_red():
    ref,cfg,e=setup();obs=[obstacle()];r,x=update(e,[0.,0.,0.,0.],obs,0.)
    old=x['path'];i=int(np.argmin(abs(old['xy'][:,0]-6.)))
    pose=np.r_[old['xy'][i],old['yaw'][i],3.]
    probe=dict(id=2,center=np.array([10.884615384615383,-.2857142857142865,1.]),size=np.array([.1,.1,1.]),yaw=0.)
    obs.append(probe);r=inspect_candidates(pose,obs,cfg,ref,reference_source='GLOBAL_PATH')
    assert all(p['state']=='RED' for p in r['paths'])
    x=e.update(r,pose,obs,1.,1)
    assert x['path'] is not None and x['path'].get('retained')
    assert e.validate(x['path'],pose,obs)[0]
    assert r['paths'][r['selected_index']]['state']=='BLUE'
    e.mode='STOPPED'
    r,x=update(e,pose,obs,1.1)
    assert x['state']=='FOLLOW_LOCAL' and x['path'].get('retained')


def test_normal_global_curve_uses_real_steering_limit_instead_of_maneuver_preference():
    a=np.linspace(0.,1.2,200);ref=np.c_[6*np.sin(a),6*(1-np.cos(a))]
    class CircleRoad:
        def contains(self,p,y):return bool((abs(np.linalg.norm(p-np.array([0.,6.]),axis=2)-6.)<3.5).all())
    cfg=InspectionConfig();e=LocalRouteSelector(ref,CircleRoad(),cfg)
    yaw=np.unwrap(np.arctan2(np.gradient(ref[:,1]),np.gradient(ref[:,0])))
    p=dict(xy=ref,yaw=yaw,offset=0.,global_follow=True)
    assert e.validate(p,np.zeros(4),[])[0]
    assert e.validate(dict(p,global_follow=False),np.zeros(4),[])[1]=='STEERING_LIMIT'


def test_adjacent_lane_refinement_uses_same_road_policy_and_keeps_collision_margin():
    from dataclasses import replace
    from morai_navigation.lattice_core import plan,vehicle_samples
    from morai_navigation.lattice_road import LatticeRoad
    rows=[dict(idx='a',points=[[-20.,0.,0.],[100.,0.,0.]],width_start=3.5,width_end=3.5,
               can_move_left_lane=True,left_lane_change_dst_link_idx='b'),
          dict(idx='b',points=[[-20.,3.5,0.],[100.,3.5,0.]],width_start=3.5,width_end=3.5)]
    road=LatticeRoad(rows,['a']);ref=np.c_[np.arange(0.,100.,.25),np.zeros(400)]
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05);pose=np.zeros(4)
    obs=[dict(id=1,center=np.array([25.,0.,1.]),size=np.array([4.,4.,2.]),yaw=0.)]
    old=plan(ref,pose,obs,road,replace(cfg,horizon=35.,offsets=tuple((np.arange(7)-3)*1.3)))
    assert old['selected'] is None  # Inconsistent extra road padding rejected all refinements.
    e=LocalRouteSelector(ref,road,cfg);r,x=update(e,pose,obs,1.)
    assert x['state']=='FOLLOW_LOCAL' and x['path']['offset']==pytest.approx(3.65)
    p=x['path'];assert road.contains(vehicle_samples(p['xy'],p['yaw'],cfg,0.),p['yaw'])
    assert e.validate(p,pose,obs)[0] and r['paths'][6]['state']=='BLUE'
    assert cfg.margin==.25 and road.allowed_links==frozenset(['a','b'])
    assert not road.contains(np.array([[[20.,-3.5]]]),np.zeros(1))
    # A small object outside the physical body still blocks its original
    # collision margin; road-only refinement must not remove that margin.
    probe=dict(id=2,center=np.array([30.,5.25,1.]),size=np.array([.1,.1,1.]),yaw=0.)
    assert not collides(p['xy'],p['yaw'],[probe],replace(cfg,margin=0.))
    assert e.validate(p,pose,obs+[probe])[1]=='FULL_BODY_COLLISION'


@pytest.mark.parametrize('initial',[0.,30/3.6])
@pytest.mark.parametrize('curved',[False,True])
def test_closed_loop_tracks_local_then_returns_to_original_global(initial,curved):
    ref,cfg,e=setup();obs=[obstacle()]
    if curved:
        a=np.linspace(0.,2.,801);ref=np.c_[70*np.sin(a),70*(1-np.cos(a))]
        class CircleRoad:
            def contains(self,p,y):return bool((abs(np.linalg.norm(p-np.array([0.,70.]),axis=2)-70.)<7.).all())
        e=LocalRouteSelector(ref,CircleRoad(),cfg);angle=25./70
        obs[0].update(center=np.array([70*math.sin(angle),70*(1-math.cos(angle)),1.]),yaw=angle)
    pose=np.array([0.,0.,0.,initial]);steer=0.;states=[];progress=0.
    for k in range(1600):
        if k%2==0:
            r=inspect_candidates(pose,obs,cfg,ref,progress=progress,reference_source='GLOBAL_PATH');progress=r['reference']['station']
            x=e.update(r,pose,obs,k*.05,k);assert x['path'] is not None,(pose,x)
            p=x['path'];f=Follower(np.c_[p['xy'],np.zeros((len(p['xy']),2))],30.,sign=1);f.steer=steer
            if not states or states[-1]!=x['state']:states.append(x['state'])
        speed,steer,stop=f.command(pose,0,.05);assert not stop,f.reason
        desired=min(speed/3.6,x['speed_mps']);pose[3]+=np.clip(desired-pose[3],-.15,.05)
        pose[:2]+=pose[3]*np.array([math.cos(pose[2]),math.sin(pose[2])])*.05
        pose[2]+=pose[3]/2.7*math.tan(steer*math.radians(36.25))*.05
        assert not collides(pose[None,:2],pose[None,2],obs,cfg)
        if progress>80.:break
    assert states==['FOLLOW_LOCAL','RETURN_GLOBAL','FOLLOW_GLOBAL']
    assert progress>80.


class Capture:
    def publish(self,m):self.message=m


def test_ros_adapter_never_executes_temporary_reference_and_executes_global_local_plan():
    rclpy.init();n=LatticeRoutePlanner()
    try:
        n.output=Capture();n.control_occupancy=Capture()
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=n.get_clock().now().to_msg()
        state.status=CmdAndPoseVel.VALID;state.map_id=1;state.pose.orientation.w=1.;n.on_state(state)
        objects=TrackedObstacles();objects.header=copy.deepcopy(state.header);objects.map_id=1;objects.valid=True;n.on_obstacles(objects)
        n.tick();assert not n.output.message.valid and n.output.message.blocked and not n.output.message.poses
        n.map_rows=[dict(idx='a',points=[[float(x),0.,0.] for x in range(-20,201)],width_start=3.5,width_end=3.5)]
        route=RoutePlan();route.header=copy.deepcopy(state.header);route.map_id=1;route.link_ids=['a']
        for x in np.arange(0.,150.,.25):
            p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;route.poses.append(p)
        n.on_route(route);n.tick()
        assert n.last_report['reference_source']=='GLOBAL_PATH'
        assert n.output.message.valid and not n.output.message.blocked and n.output.message.poses
        assert n.output.message.route_header==route.header
        from rclpy.serialization import serialize_message
        assert serialize_message(n.output.message) and serialize_message(n.control_occupancy.message)
        assert n.last_report['execution_state']=='FOLLOW_GLOBAL'
        assert n.count_publishers('/vehicle/control_cmd')==0
        n.objects_rx-=2.;n.tick();assert not n.output.message.valid and n.output.message.blocked
    finally:n.destroy_node();rclpy.shutdown()


def test_independent_safety_snapshot_preserves_sensor_stamp_and_rejects_stale_input():
    from morai_navigation.execution_obstacle_bridge import ExecutionObstacleBridge
    from rclpy.serialization import serialize_message
    rclpy.init();n=ExecutionObstacleBridge()
    try:
        n.pub=Capture()
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=n.get_clock().now().to_msg()
        state.status=CmdAndPoseVel.VALID;state.map_id=1;state.pose.orientation.w=1.;n.on_state(state)
        objects=TrackedObstacles();objects.header=copy.deepcopy(state.header);objects.map_id=1;objects.valid=True
        n.on_obstacles(objects);n.tick()
        assert n.pub.message.valid and n.pub.message.header.stamp==objects.header.stamp
        assert serialize_message(n.pub.message)
        assert n.count_publishers('/vehicle/control_cmd')==0
        n.objects_rx-=2.;n.tick()
        assert not n.pub.message.valid
    finally:n.destroy_node();rclpy.shutdown()


@pytest.mark.parametrize('arrival',['clear','new_obstacle','missing','new_route'])
def test_slow_search_requires_latest_full_path_revalidation(arrival):
    import time
    from geometry_msgs.msg import Point,Vector3
    from vehicle_state_interface_msgs.msg import TrackedObstacle
    rclpy.init();n=LatticeRoutePlanner()
    try:
        n.output=Capture();n.control_occupancy=Capture()
        state=CmdAndPoseVel();state.header.frame_id='mgeo_local';state.header.stamp=n.get_clock().now().to_msg()
        state.status=CmdAndPoseVel.VALID;state.map_id=1;state.pose.orientation.w=1.;n.on_state(state)
        objects=TrackedObstacles();objects.header=copy.deepcopy(state.header);objects.map_id=1;objects.valid=True;n.on_obstacles(objects)
        n.map_rows=[dict(idx='a',points=[[float(x),0.,0.] for x in range(-20,201)],width_start=3.5,width_end=3.5)]
        route=RoutePlan();route.header=copy.deepcopy(state.header);route.map_id=1;route.link_ids=['a']
        for x in np.arange(0.,150.,.25):
            p=PoseStamped();p.pose.position.x=float(x);p.pose.orientation.w=1.;route.poses.append(p)
        n.on_route(route);original=n.selector.update
        def slow(*args):
            selected=original(*args);time.sleep(.35)
            if arrival!='missing':
                fresh=copy.deepcopy(state);fresh.header.stamp=n.get_clock().now().to_msg()
                latest=copy.deepcopy(objects);latest.header=copy.deepcopy(fresh.header)
                if arrival=='new_obstacle':
                    o=TrackedObstacle();o.id=1;o.pose.position=Point(x=8.,z=1.);o.pose.orientation.w=1.
                    o.size=Vector3(x=2.,y=4.,z=2.);o.last_observed_stamp=latest.header.stamp
                    o.occupied_footprint=[Point(x=x,y=y) for x,y in [(7.,-2.),(9.,-2.),(9.,2.),(7.,2.)]];latest.objects=[o]
                n.input_mailbox.put('state',fresh);n.input_mailbox.put('objects',latest)
                if arrival=='new_route':n.input_mailbox.put('route',copy.deepcopy(route))
            return selected
        n.selector.update=slow;n.tick();msg=n.output.message
        if arrival=='clear':
            assert msg.valid and not msg.blocked and msg.poses
            assert msg.obstacle_stamp==n.objects.header.stamp
            assert n.last_report['execution_revalidated_latest_inputs']
        else:
            assert msg.blocked and not msg.valid and not msg.poses
            expected={'new_obstacle':'LATEST_INPUT_RECHECK: FULL_BODY_COLLISION','missing':'Vehicle state stale','new_route':'ROUTE_CHANGED_DURING_CALCULATION'}[arrival]
            assert n.last_report['execution_reason']==expected
            assert not any(p['state']=='BLUE' for p in n.last_report['candidates'])
        assert n.count_publishers('/vehicle/control_cmd')==0
    finally:n.destroy_node();rclpy.shutdown()
