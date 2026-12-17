"""Independent observer: reads route/state/occupancy, publishes merge proposals.

It never publishes vehicle commands, existing planner paths or safety overrides.
"""
from morai_common.obstacle_age import age_limit, age_stop_enabled, receive_expired, retain_observation

import json,math,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import rclpy
from morai_common.executor import spin as morai_spin
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
from rcl_interfaces.msg import ParameterDescriptor
from std_msgs.msg import String
from nav_msgs.msg import Path as PathMsg
from geometry_msgs.msg import PoseStamped
from vehicle_state_interface_msgs.msg import RoutePlan,CmdAndPoseVel,TrackedObstacles
from morai_common.occupancy import decode_occupancy,stamp_seconds
from .geometry import Line
from .map_sections import MergeMap
from .gap import Policy,MergeAdvisor


class MergeAdvisorNode(Node):
    def __init__(self):
        super().__init__('merge_advisor')
        def param(k,v):return self.declare_parameter(k,v,ParameterDescriptor(read_only=True)).value
        self.frame=param('frame_id','mgeo_local')
        self.obstacle_age_stop_enabled=param('obstacle_age_stop_enabled',True)
        self.policy=Policy(**{k:param(k,v)for k,v in asdict(Policy()).items()});self.policy.validate()
        self.state_timeout=float(param('state_timeout_s',.3));self.object_timeout=float(param('object_timeout_s',.5))
        self.coverage_timeout=float(param('coverage_timeout_s',.3));self.proposal_lifetime=float(param('proposal_lifetime_s',.25))
        if not all(math.isfinite(v)and 0<v<=.5 for v in
                   (self.state_timeout,self.object_timeout,self.coverage_timeout,self.proposal_lifetime)):
            raise ValueError('Invalid merge input deadlines')
        self.map=MergeMap(json.loads((Path(param('map_path',''))/'link_set.json').read_text()))
        self.state=None;self.objects=None;self.route=None;self.coverage=None
        self.state_rx=self.objects_rx=self.coverage_rx=0.;self.advisor=None;self.route_error='WAIT_ROUTE'
        self.route_key=None
        self.last_report=None;self.last_intent=None;self.latest_scene=None
        q=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        latched=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(RoutePlan,'/planning/route',self.on_route,latched)
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_state,q)
        self.create_subscription(TrackedObstacles,'/safety/current_obstacles',self.on_objects,q)
        self.create_subscription(String,'/perception/merge_coverage',self.on_coverage,1)
        self.status=self.create_publisher(String,'/merge_advisor/status',1)
        self.intent=self.create_publisher(String,'/merge_advisor/intent',1)
        self.target_pub=self.create_publisher(PathMsg,'/merge_advisor/target_centerline',1)
        self.reference_pub=self.create_publisher(PathMsg,'/merge_advisor/reference_request',1)
        self.create_timer(.1,self.tick)
        self.get_logger().info('Merge advisor only: no vehicle/planner/safety command publishers')

    def on_state(self,m):self.state=m;self.state_rx=time.monotonic()
    def on_objects(self,m):
        retained=retain_observation(self,self.objects,m)
        if retained is not m:return
        self.objects=m;self.objects_rx=time.monotonic()

    def on_coverage(self,m):
        try:
            value=json.loads(m.data)
            if not isinstance(value,dict):raise ValueError('Coverage is not an object')
            self.coverage=value;self.coverage_rx=time.monotonic()
        except (ValueError,TypeError):self.coverage=None

    def on_route(self,m):
        self.route=m;self.route_key=[m.header.stamp.sec,m.header.stamp.nanosec]
        self.advisor=None;self.coverage=None
        try:
            if m.header.frame_id!=self.frame or m.map_id<0 or not m.poses or not m.link_ids:
                raise ValueError('WAIT_VALID_ROUTE')
            if stamp_seconds(m.header.stamp)<=0:raise ValueError('Invalid route stamp')
            reference=Line([[p.pose.position.x,p.pose.position.y,p.pose.position.z]for p in m.poses])
            sections=self.map.sections(reference,list(m.link_ids))
            self.advisor=MergeAdvisor(reference,sections,self.policy);self.route_error=None
        except (ValueError,KeyError,TypeError)as e:self.route_error=str(e)

    def _coverage(self,section,now):
        c=self.coverage
        if not isinstance(c,dict):return None
        stamp=c.get('stamp_s')
        key=c.get('route_stamp')
        if (not isinstance(stamp,(int,float))or isinstance(stamp,bool)or not math.isfinite(stamp)
                or not 0<=now-stamp<=self.coverage_timeout
                or not 0<=time.monotonic()-self.coverage_rx<=self.coverage_timeout
                or c.get('frame_id')!=self.frame or type(c.get('map_id'))is not int or c.get('map_id')!=self.route.map_id
                or not isinstance(key,list)or len(key)!=2 or not all(type(v)is int for v in key)
                or key!=self.route_key or c.get('target_link')!=section.target_link):return None
        return c

    def _path(self,line,start,end,stamp):
        msg=PathMsg();msg.header.frame_id=self.frame;msg.header.stamp=stamp
        if line is None or end<=start:return msg
        points=line.slice(start,end)
        for i,p in enumerate(points):
            pose=PoseStamped();pose.header=msg.header
            pose.pose.position.x=float(p[0]);pose.pose.position.y=float(p[1]);pose.pose.position.z=float(p[2])
            following=points[min(len(points)-1,i+1)]-points[max(0,i-1)]
            yaw=math.atan2(following[1],following[0])
            pose.pose.orientation.z=math.sin(yaw/2);pose.pose.orientation.w=math.cos(yaw/2)
            msg.poses.append(pose)
        return msg

    def _supplement_scene(self,pose,decoded,objects,section,coverage,now):
        return decoded,objects,coverage

    def motion_reference(self):return None

    def _gap_objects(self,decoded,now=None):
        now=self.get_clock().now().nanoseconds/1e9 if now is None else now
        by_id={o.id:o for o in self.objects.objects};objects=[]
        for obj in decoded:
            source=by_id[obj['id']]
            support=np.array([[p.x,p.y]for p in source.observed_points],float)
            observed=stamp_seconds(source.last_observed_stamp)if len(support)else stamp_seconds(self.objects.header.stamp)
            if not len(support):
                # The occupied polygon includes collision padding. Association
                # uses the original measured box; the padded polygon remains
                # mandatory collision occupancy and is never discarded.
                p=source.pose.position;q=source.pose.orientation
                yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
                c,s=math.cos(yaw),math.sin(yaw)
                half=np.array([source.size.x,source.size.y])*.5
                support=np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])*half
                support=support@np.array([[c,s],[-s,c]])+[p.x,p.y]
            objects.append(dict(id=obj['id'],polygon=obj['polygon'],velocity=obj['velocity'],
                uncertainty_m=float(source.uncertainty_m)+obj['extra_padding'],
                velocity_uncertainty_mps=obj['velocity_uncertainty'],height_m=float(obj['center'][2]),
                observed_points=support,observation_stamp_s=observed,
                motion_verified=bool(source.motion_verified),coasting=bool(source.coasting),partial=obj['partial']))
        return objects

    def tick(self):
        self.latest_scene=None
        stamp=self.get_clock().now().to_msg();now=stamp_seconds(stamp)
        report=dict(state='WAIT_INPUT',merge_allowed=False,advisory_only=True,
                    stamp_s=now,frame_id=self.frame,map_id=self.route.map_id if self.route else -1,
                    route_stamp=self.route_key,reason=None)
        request=dict(valid=False,advisory_only=True,stamp_s=now,valid_until_s=now,
                     frame_id=self.frame,map_id=report['map_id'],route_stamp=self.route_key)
        target=self._path(None,0,0,stamp);reference=self._path(None,0,0,stamp)
        try:
            if self.advisor is None:raise ValueError(self.route_error or 'WAIT_ROUTE')
            m=self.state
            if m is None or m.status!=CmdAndPoseVel.VALID:raise ValueError('WAIT_VALID_STATE')
            if (m.header.frame_id!=self.frame or m.map_id!=self.route.map_id
                    or not 0<=now-stamp_seconds(m.header.stamp)<=self.state_timeout
                    or not 0<=time.monotonic()-self.state_rx<=self.state_timeout):raise ValueError('STATE_STALE_OR_MISMATCH')
            p=m.pose.position;q=m.pose.orientation
            values=[p.x,p.y,p.z,q.x,q.y,q.z,q.w,m.twist.linear.x]
            if not all(math.isfinite(v)for v in values):raise ValueError('Nonfinite state')
            if not .99<=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w<=1.01:raise ValueError('Invalid orientation')
            yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
            pose=np.array([p.x,p.y,yaw,m.twist.linear.x])
            if self.objects is None or receive_expired(self,self.objects_rx,self.object_timeout):
                raise ValueError('WAIT_FRESH_OCCUPANCY')
            st=getattr(self,'advisor_stage_ms',None);t0=time.monotonic()
            def stage(name):
                nonlocal t0
                if st is not None:
                    t=time.monotonic();st[name]=round(st.get(name,0.)+(t-t0)*1000.,1);t0=t
            decoded,scan=decode_occupancy(self.objects,now,self.frame,m.map_id,age_limit(self,self.object_timeout))
            objects=self._gap_objects(decoded,now);stage('decode_gap_objects')
            # Keep route-progress continuity. Teleports require a new route;
            # never jump to another visit of a looping route to obtain a gap.
            try:
                progress=self.advisor.route.project(pose[:2],previous=self.advisor.progress,unique=True).station
            except ValueError as error:
                if str(error)!='Ambiguous centreline projection':raise
                try:
                    progress=self.advisor.route.project(pose[:2],previous=self.advisor.progress,heading=pose[2],unique=True).station
                except ValueError as error2:
                    if str(error2)!='Ambiguous centreline projection':raise
                    progress=self.advisor.route.project(pose[:2],previous=self.advisor.progress,heading=pose[2],unique=False).station
            sections=[s for s in self.advisor.sections if s.end_s+2.>=progress]
            section=sections[0]if sections else None
            stage('project_sections')
            coverage=self._coverage(section,now)if section else None;stage('coverage')
            decoded,objects,coverage=self._supplement_scene(pose,decoded,objects,section,coverage,now);stage('supplement_scene')
            self.latest_scene=dict(pose=pose,objects=decoded,gap_objects=objects,scan=scan,
                                   section=section,coverage=coverage,now=now)
            options=dict(allow_departure=getattr(self,'merge_in_progress',False))
            motion_reference=self.motion_reference()
            if motion_reference is not None:options['tracking_reference']=motion_reference
            result=self.advisor.update(pose,objects,coverage,scan,now,**options);report.update(result);stage('advisor_update')
            if st is not None:st['section_ahead_m']=round(section.start_s-progress,1) if section else None
            report.update(state_stamp_s=stamp_seconds(m.header.stamp),obstacle_stamp_s=stamp_seconds(self.objects.header.stamp),
                          map_rejections=self.map.rejections)
            if getattr(self,'simulator_enabled',False):report['simulator_objects']=self.simulator_audit
            if section:
                at=section.target.project(pose[:2]).station
                target=self._path(section.target,max(0.,at-10.),min(section.target.length,at+100.),stamp)
                if result.get('reference_request'):
                    reference=target
                    request.update(valid=True,valid_until_s=now+self.proposal_lifetime,target_link=section.target_link,
                        downstream_route_lane=section.downstream_route_lane,section_key=section.key,
                        state_stamp_s=report['state_stamp_s'],obstacle_stamp_s=report['obstacle_stamp_s'],
                        reference_topic='/merge_advisor/reference_request',reference_stamp=[stamp.sec,stamp.nanosec])
        except (ValueError,KeyError,TypeError,IndexError)as e:
            self.latest_scene=None
            if self.advisor:self.advisor.invalidate()
            report['reason']=str(e)
        self.last_report=report;self.last_intent=request
        self.status.publish(String(data=json.dumps(report,allow_nan=False)))
        self.intent.publish(String(data=json.dumps(request,allow_nan=False)))
        self.target_pub.publish(target);self.reference_pub.publish(reference)


def main(args=None):
    rclpy.init(args=args);node=None
    try:node=MergeAdvisorNode();morai_spin(node)
    except KeyboardInterrupt:pass
    finally:
        if node:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
