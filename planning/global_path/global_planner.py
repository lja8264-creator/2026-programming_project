"""RViz goal -> directed MGeo shortest route, using shared vehicle state."""
import json
import math
import time
from pathlib import Path

import numpy as np
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, PoseArray
from nav_msgs.msg import Path as RosPath
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, RoutePlan

from .common import fresh_state, parameter, run
from .planner_core import Planner
from .route_regularization import regularize_route
from .tight_bend_widening import widen_tight_bends
from .lattice_road import LatticeRoad
from .lattice_inspection import InspectionConfig


class GlobalPlanner(Node):
    def __init__(self):
        super().__init__('global_planner')
        default=str(Path(get_package_share_directory('morai_navigation'))/'maps/katri')
        self.planner=Planner(Path(parameter(self,'map_path',default))/'link_set.json',
                             allow_lane_changes=parameter(self,'allow_lane_changes',True),
                             lane_change_length=parameter(self,'lane_change_length',20.0))
        self.frame=parameter(self,'frame_id','mgeo_local')
        self.route_regularization_sigma=parameter(self,'route_regularization_sigma_m',0.)
        self.tight_bend_widening=bool(parameter(self,'tight_bend_widening_enabled',False))
        self.tight_bend_min_radius=parameter(self,'tight_bend_min_radius_m',8.)
        self.tight_bend_target_radius=parameter(self,'tight_bend_target_radius_m',10.)
        if not math.isfinite(self.route_regularization_sigma) or self.route_regularization_sigma<0:
            raise ValueError('Invalid route regularization scale')
        self.route_geometry=InspectionConfig(**{k:parameter(self,k,v) for k,v in dict(
            front=3.5,rear=1.2,half_width=1.05,wheelbase=2.7,max_steer_deg=36.25,
            steering_command_limit=1.,margin=.25).items()})
        self.lane_change_penalty=parameter(self,'lane_change_penalty_m',30./3.6*2.)
        if not math.isfinite(self.lane_change_penalty) or self.lane_change_penalty<0:raise ValueError('Invalid lane change penalty')
        self.waypoint_lane_tolerance=parameter(self,'waypoint_lane_tolerance_m',5.0)
        if not math.isfinite(self.waypoint_lane_tolerance) or self.waypoint_lane_tolerance<0:
            raise ValueError('Invalid waypoint lane tolerance')
        self.append_goals=parameter(self,'append_goals',True)
        self.save_path=Path(parameter(self,'save_path',str(Path.home()/'.ros/morai_navigation/last_plan.json')))
        self.state=None;self.rx=0.;self.points=None;self.waypoints=[];self.links=[]
        self.plan_map=None;self.started=False;self.active=False;self.lane_changes=[];self.reason='WAIT GOAL'
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.path_pub=self.create_publisher(RosPath,'/mgeo/planned_path',qos)
        self.waypoint_pub=self.create_publisher(PoseArray,'/mgeo/waypoints',qos)
        self.route_pub=self.create_publisher(RoutePlan,'/planning/route',qos)
        self.route_stamp=None
        self.status_pub=self.create_publisher(String,'/navigation/planner_status',qos)
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_state,10)
        self.create_subscription(PoseStamped,'/goal_pose',self.goal,10)
        # Destination change while driving (parking supervisor: parking sign -> lot entrance). The notice carries
        # the stamp of the route that follows, so path_tracker continues the mission instead of ending it.
        self.redirect_pub=self.create_publisher(String,'/navigation/route_redirect',qos)
        self.create_subscription(PoseStamped,'/mgeo/redirect_goal',self.redirect,10)
        self.create_subscription(PoseStamped,'/mgeo/extend_goal',self.extend,10)
        self.create_subscription(String,'/navigation/controller_status',self.on_controller,10)
        self.create_service(Trigger,'/mgeo/clear_route',self.clear)
        self.create_timer(.5,self.status)
        self.publish_path()

    def on_state(self,msg):
        prev=self.state;prev_rx=getattr(self,'rx',0.)
        self.state=msg;self.rx=time.monotonic()
        if self.plan_map is not None and (msg.map_id!=self.plan_map or msg.status==CmdAndPoseVel.MAP_CHANGED):
            self.reset('Map changed: route cleared');return
        if (self.waypoints and prev is not None
                and msg.status==CmdAndPoseVel.VALID and prev.status==CmdAndPoseVel.VALID):
            dt=max(0.,self.rx-prev_rx)
            p0,p1=prev.pose.position,msg.pose.position
            jump=math.hypot(p1.x-p0.x,p1.y-p0.y)
            max_v=max(abs(prev.twist.linear.x),abs(msg.twist.linear.x))
            if dt<2.5 and jump>max(6.0,max_v*(dt+.3)+4.0):
                # Node mode re-chains every waypoint from the new pose, exactly as
                # single-goal mode replans to its goal.
                targets=list(self.waypoints) if self.append_goals else [self.waypoints[-1]]
                self.get_logger().info(f'Pose reset detected (jump={jump:.1f}m); auto-replanning to active goal')
                if self.append_goals:self.reset('Pose reset: re-chaining waypoints')
                for tx,ty,tyaw in targets:
                    g=PoseStamped();g.header.frame_id=self.frame;g.header.stamp=msg.header.stamp
                    g.pose.position.x=float(tx);g.pose.position.y=float(ty)
                    g.pose.orientation.z=math.sin(tyaw/2.);g.pose.orientation.w=math.cos(tyaw/2.)
                    self.goal(g)

    def on_controller(self,msg):
        try:
            data=json.loads(msg.data)
            if data.get('route_stamp') != self.route_stamp:
                return
            self.active=bool(data['active'])
            self.started=self.started or bool(data.get('started',False))
        except (ValueError,KeyError,TypeError):
            pass

    def goal(self,msg):
        try:
            pose=fresh_state(self,self.state,self.rx,self.frame)
            if self.append_goals and (self.active or (self.started and abs(pose[3])>.1)):
                raise ValueError('Stop before changing destinations')
            if msg.header.frame_id!=self.frame:raise ValueError('Goal frame must be '+self.frame)
            p,q=msg.pose.position,msg.pose.orientation
            components=(p.x,p.y,q.x,q.y,q.z,q.w)
            if not all(math.isfinite(v) for v in components):raise ValueError('Invalid goal')
            norm=math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)
            if norm<1e-6:raise ValueError('Goal orientation missing')
            x,y,z,w=[v/norm for v in (q.x,q.y,q.z,q.w)]
            target=[p.x,p.y,math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))]
            if self.started or self.active:self.reset('Mission replaced by new goal')
            # Keep user-selected waypoints in order; replacement remains an opt-out mode.
            previous_waypoints=self.waypoints if self.append_goals else []
            previous_points=self.points if self.append_goals else None
            previous_links=self.links if self.append_goals else []
            previous_changes=self.lane_changes if self.append_goals else []
            origin=previous_waypoints[-1] if previous_waypoints else pose
            requested_target=list(target)
            if self.append_goals:
                segment,ids,target=self.planner.route_waypoint(origin,target,
                    tolerance_m=self.waypoint_lane_tolerance,lane_change_penalty_m=self.lane_change_penalty)
            else:
                segment,ids=self.planner.route(origin,target,lane_change_penalty_m=self.lane_change_penalty)
            conditioning=dict(accepted=False,reason='DISABLED')
            if getattr(self,'route_regularization_sigma',0.):
                road=LatticeRoad(list(self.planner.links.values()),ids,self.planner.allow_lane_changes)
                segment,conditioning=regularize_route(segment,road,self.route_geometry,
                    sigma_m=self.route_regularization_sigma)
            widening=dict(enabled=False)
            if getattr(self,'tight_bend_widening',False):
                # Wider arc only where a non-intersection bend is tighter than the car can track.
                road=LatticeRoad(list(self.planner.links.values()),ids,self.planner.allow_lane_changes)
                segment,widening=widen_tight_bends(segment,ids,self.planner.links,road,self.route_geometry,
                    min_radius_m=self.tight_bend_min_radius,target_radius_m=self.tight_bend_target_radius)
                for bend in widening.get('bends',[]):
                    if bend.get('widened'):
                        self.get_logger().info(f"tight bend widened at {bend['at']}: R {bend['radius_m']} -> {bend['new_radius_m']} m, shift {bend['max_shift_m']} m")
            points=segment if previous_points is None else np.vstack([previous_points,segment[1:]])
            points=points[np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>.001]]
            links=previous_links+ids
            # A waypoint can lie inside one link; don't count that link twice.
            links=[key for index,key in enumerate(links) if index==0 or key!=links[index-1]]
            # Save before committing, so a save failure cannot silently arm a new route.
            payload={'algorithm':'dijkstra','frame':self.frame,'map_id':self.state.map_id,
                     'route_cost':'distance_plus_lane_change_penalty','lane_change_penalty_m':self.lane_change_penalty,
                     'links':links,'points':points.tolist(),'waypoints':previous_waypoints+[target],
                     'append_goals':self.append_goals,
                     'last_requested_waypoint':requested_target,
                     'waypoint_lane_tolerance_m':self.waypoint_lane_tolerance,
                     'lane_changes':previous_changes+self.planner.last_lane_changes,
                     'reference_conditioning':conditioning,
                     'tight_bend_widening':widening,
                     'length_m':float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())}
            self.save_path.parent.mkdir(parents=True,exist_ok=True)
            temp=self.save_path.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2));temp.replace(self.save_path)
            self.points=points;self.links=links;self.waypoints=previous_waypoints+[target];self.plan_map=self.state.map_id
            self.lane_changes=payload['lane_changes']
            self.reason=f'READY: {len(self.waypoints)} waypoints, {len(links)} links, {len(points)} points, {payload["length_m"]:.1f}m; manual start required'
            self.publish_path()
        except (ValueError,OSError) as error:
            self.reason=str(error)
        self.get_logger().info(self.reason);self.status()

    def redirect(self,msg):
        """Replace the destination from the current pose, also while driving; /goal_pose keeps its rules."""
        try:
            pose=fresh_state(self,self.state,self.rx,self.frame)
            if msg.header.frame_id!=self.frame:raise ValueError('Goal frame must be '+self.frame)
            p,q=msg.pose.position,msg.pose.orientation
            if not all(math.isfinite(v) for v in (p.x,p.y,q.x,q.y,q.z,q.w)):raise ValueError('Invalid goal')
            norm=math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)
            if norm<1e-6:raise ValueError('Goal orientation missing')
            x,y,z,w=[v/norm for v in (q.x,q.y,q.z,q.w)]
            target=[p.x,p.y,math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))]
            segment,ids=self.planner.route(pose,target,lane_change_penalty_m=self.lane_change_penalty)
            conditioning=dict(accepted=False,reason='DISABLED')
            if getattr(self,'route_regularization_sigma',0.):
                road=LatticeRoad(list(self.planner.links.values()),ids,self.planner.allow_lane_changes)
                segment,conditioning=regularize_route(segment,road,self.route_geometry,sigma_m=self.route_regularization_sigma)
            widening=dict(enabled=False)
            if getattr(self,'tight_bend_widening',False):
                road=LatticeRoad(list(self.planner.links.values()),ids,self.planner.allow_lane_changes)
                segment,widening=widen_tight_bends(segment,ids,self.planner.links,road,self.route_geometry,
                    min_radius_m=self.tight_bend_min_radius,target_radius_m=self.tight_bend_target_radius)
            points=segment[np.r_[True,np.linalg.norm(np.diff(segment,axis=0),axis=1)>.001]]
            links=[key for index,key in enumerate(ids) if index==0 or key!=ids[index-1]]
            payload={'algorithm':'dijkstra','frame':self.frame,'map_id':self.state.map_id,
                     'route_cost':'distance_plus_lane_change_penalty','lane_change_penalty_m':self.lane_change_penalty,
                     'links':links,'points':points.tolist(),'waypoints':[target],'append_goals':self.append_goals,
                     'last_requested_waypoint':list(target),'redirect':True,
                     'waypoint_lane_tolerance_m':self.waypoint_lane_tolerance,
                     'lane_changes':self.planner.last_lane_changes,'reference_conditioning':conditioning,
                     'tight_bend_widening':widening,
                     'length_m':float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())}
            self.save_path.parent.mkdir(parents=True,exist_ok=True)
            temp=self.save_path.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2));temp.replace(self.save_path)
            self.points=points;self.links=links;self.waypoints=[target];self.plan_map=self.state.map_id
            self.lane_changes=payload['lane_changes'];self.active=False
            stamp=self.get_clock().now().to_msg()
            self.redirect_pub.publish(String(data=json.dumps({'route_stamp':[stamp.sec,stamp.nanosec],
                'target':target,'speed_mps':float(pose[3])})))
            self.reason=f'READY: redirected while {"driving" if abs(pose[3])>.1 else "stopped"}, {len(links)} links, {payload["length_m"]:.1f}m'
            self.publish_path(stamp)
        except (ValueError,OSError) as error:
            self.reason='Redirect rejected: '+str(error)
        self.get_logger().info(self.reason);self.status()

    def extend(self,msg):
        """Add one goal after the user's route, also while driving: the user's route stays exactly as it is
        (from the car onwards) and the new goal is routed from its last waypoint, like an appended /goal_pose."""
        try:
            pose=fresh_state(self,self.state,self.rx,self.frame)
            if msg.header.frame_id!=self.frame:raise ValueError('Goal frame must be '+self.frame)
            if self.points is None or not self.waypoints:raise ValueError('No route to extend')
            p,q=msg.pose.position,msg.pose.orientation
            if not all(math.isfinite(v) for v in (p.x,p.y,q.x,q.y,q.z,q.w)):raise ValueError('Invalid goal')
            norm=math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)
            if norm<1e-6:raise ValueError('Goal orientation missing')
            x,y,z,w=[v/norm for v in (q.x,q.y,q.z,q.w)]
            target=[p.x,p.y,math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))]
            segment,ids,target=self.planner.route_waypoint(self.waypoints[-1],target,
                tolerance_m=self.waypoint_lane_tolerance,lane_change_penalty_m=self.lane_change_penalty)
            conditioning=dict(accepted=False,reason='DISABLED')
            if getattr(self,'route_regularization_sigma',0.):
                road=LatticeRoad(list(self.planner.links.values()),ids,self.planner.allow_lane_changes)
                segment,conditioning=regularize_route(segment,road,self.route_geometry,sigma_m=self.route_regularization_sigma)
            widening=dict(enabled=False)
            if getattr(self,'tight_bend_widening',False):
                road=LatticeRoad(list(self.planner.links.values()),ids,self.planner.allow_lane_changes)
                segment,widening=widen_tight_bends(segment,ids,self.planner.links,road,self.route_geometry,
                    min_radius_m=self.tight_bend_min_radius,target_radius_m=self.tight_bend_target_radius)
            # keep the user's route from a few metres behind the car (it is being driven right now)
            old=np.asarray(self.points,float);near=int(np.argmin(np.hypot(old[:,0]-pose[0],old[:,1]-pose[1])))
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(old,axis=0),axis=1))]
            keep=int(np.searchsorted(arc,max(0.,arc[near]-10.)))
            points=np.vstack([old[keep:],segment[1:]])
            points=points[np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>.001]]
            links=list(self.links)+list(ids)
            links=[key for index,key in enumerate(links) if index==0 or key!=links[index-1]]
            payload={'algorithm':'dijkstra','frame':self.frame,'map_id':self.state.map_id,
                     'route_cost':'distance_plus_lane_change_penalty','lane_change_penalty_m':self.lane_change_penalty,
                     'links':links,'points':points.tolist(),'waypoints':self.waypoints+[target],'append_goals':self.append_goals,
                     'last_requested_waypoint':list(target),'extended':True,
                     'waypoint_lane_tolerance_m':self.waypoint_lane_tolerance,
                     'lane_changes':list(self.lane_changes)+self.planner.last_lane_changes,'reference_conditioning':conditioning,
                     'tight_bend_widening':widening,
                     'length_m':float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())}
            self.save_path.parent.mkdir(parents=True,exist_ok=True)
            temp=self.save_path.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2));temp.replace(self.save_path)
            self.points=points;self.links=links;self.waypoints=self.waypoints+[target];self.plan_map=self.state.map_id
            self.lane_changes=payload['lane_changes'];self.active=False
            stamp=self.get_clock().now().to_msg()
            # same handover as redirect(): the tracker keeps the running mission on this route
            self.redirect_pub.publish(String(data=json.dumps({'route_stamp':[stamp.sec,stamp.nanosec],
                'target':target,'speed_mps':float(pose[3]),'extended':True})))
            self.reason=f'READY: user route extended while {"driving" if abs(pose[3])>.1 else "stopped"}, {len(self.waypoints)} waypoints, {len(links)} links, {payload["length_m"]:.1f}m'
            self.publish_path(stamp)
        except (ValueError,OSError) as error:
            self.reason='Extend rejected: '+str(error)
        self.get_logger().info(self.reason);self.status()

    def publish_path(self,stamp=None):
        msg=RosPath();msg.header.frame_id=self.frame;msg.header.stamp=stamp or self.get_clock().now().to_msg()
        if self.points is not None:
            heading=np.arctan2(np.gradient(self.points[:,1]),np.gradient(self.points[:,0]))
            for (x,y),yaw in zip(self.points,heading):
                p=PoseStamped();p.header=msg.header;p.pose.position.x=float(x);p.pose.position.y=float(y)
                p.pose.orientation.z=math.sin(yaw/2);p.pose.orientation.w=math.cos(yaw/2);msg.poses.append(p)
        route=RoutePlan();route.header=msg.header;route.map_id=self.plan_map if self.plan_map is not None else -1
        route.poses=msg.poses;route.link_ids=self.links
        self.route_stamp=[msg.header.stamp.sec,msg.header.stamp.nanosec]
        self.route_pub.publish(route)
        self.path_pub.publish(msg)
        marks=PoseArray();marks.header=msg.header
        for x,y,yaw in self.waypoints:
            p=PoseStamped().pose;p.position.x=float(x);p.position.y=float(y)
            p.orientation.z=math.sin(yaw/2);p.orientation.w=math.cos(yaw/2);marks.poses.append(p)
        self.waypoint_pub.publish(marks)

    def reset(self,reason):
        self.points=None;self.waypoints=[];self.links=[];self.plan_map=None
        self.started=False;self.active=False;self.lane_changes=[];self.reason=reason;self.publish_path();self.status()

    def clear(self,req,res):
        self.reset('WAIT GOAL: route cleared');res.success=True;res.message=self.reason;return res

    def status(self):
        self.status_pub.publish(String(data=json.dumps({'message':self.reason,'map_id':self.plan_map,
                                                       'links':self.links,'waypoints':len(self.waypoints),
                                                       'append_goals':self.append_goals,
                                                       'length_m':float(np.linalg.norm(np.diff(self.points,axis=0),axis=1).sum()) if self.points is not None else 0.,
                                                       'lane_changes_supported':self.planner.allow_lane_changes,
                                                       'lane_change_penalty_m':self.lane_change_penalty,
                                                       'lane_changes':self.lane_changes})))


def main(args=None):
    run(GlobalPlanner,args)
