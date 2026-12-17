"""Project LiDAR boxes into MGeo using scan-time vehicle pose, not latest pose."""
import math
import time
import signal
from threading import RLock
import json
from collections import Counter, deque
from pathlib import Path
from ament_index_python.packages import get_package_share_directory

import numpy as np
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Point, TransformStamped, Vector3
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from morai_common.executor import make_single_executor
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from rclpy.time import Time
from rclpy.signals import SignalHandlerOptions
from tf2_ros import Buffer, TransformBroadcaster, TransformException
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, LidarObstacles, RoutePlan, TrackedObstacle, TrackedObstacles
from visualization_msgs.msg import Marker, MarkerArray

from morai_vehicle_interface.vehicle_state_subscriber import decode_state
from .detection_core import apply_transform, oriented_box
from .box_fitting import fit_observed_box
from .obstacle_tracking import ObstacleTracker
from .canonical_occupancy import estimated_box,occupied_geometry
from .static_walls import StaticWalls
from .route_display import intersects_route
from .structure_outline import wall_segments, ground_surface_patch, far_flat_sheet
from .road_mask import RoadMask
from .target_motion import forecast


def normalized_quaternion(q):
    values=np.asarray(q,float)
    norm=float(np.linalg.norm(values))
    if not np.isfinite(values).all() or norm<1e-8:raise ValueError('Invalid vehicle quaternion')
    return values/norm


def global_box(center, size, transform, local_orientation=(0.,0.,0.,1.)):
    """Compose an existing local OBB pose with the vehicle-to-map transform."""
    size=np.asarray(size,float)
    if size.shape!=(3,) or not np.isfinite(size).all() or np.any(size<0):
        raise ValueError('Invalid obstacle box size')
    point=np.asarray(center,float)
    if point.shape!=(3,) or not np.isfinite(point).all():raise ValueError('Invalid obstacle center')
    t,q=transform.transform.translation,transform.transform.rotation
    quaternion=normalized_quaternion((q.x,q.y,q.z,q.w))
    position=apply_transform([point],(t.x,t.y,t.z),quaternion)[0]
    local=normalized_quaternion(local_orientation)
    x,y,z,w=quaternion;a,b,c,d=local
    combined=np.array([w*a+x*d+y*c-z*b,w*b-x*c+y*d+z*a,
                       w*c+x*b-y*a+z*d,w*d-x*a-y*b-z*c])
    return position,size,normalized_quaternion(combined)


class MapObstacleView(Node):
    """Reuse existing odometry/state, publishing global boxes and vehicle TF."""
    def __init__(self):
        super().__init__('map_obstacle_view')
        def param(name,value):return self.declare_parameter(name,value,ParameterDescriptor(read_only=True)).value
        self.frame=param('map_frame','mgeo_local');self.base=param('vehicle_frame','base_link')
        self.state_timeout=param('state_timeout',.3);self.scan_timeout=param('scan_timeout',.5)
        self.display_max_age=param('display_max_age',.8)
        self.coasting_frames=0;self.clear_events=0;self.was_cleared=False
        self.last_processed_key=None
        self.processed_scans=0;self.processing_ms=0.
        self.publish_tf=param('publish_vehicle_tf',True);self.labels=param('show_labels',False)
        self.show_occupancy_outline=param('show_occupancy_outline',False)
        self.tracking_enabled=param('tracking_enabled',True)
        self.outlines=param('structure_outlines',True)
        self.suppress_low=param('suppress_low_surfaces',True)
        self.surface_ceiling=param('ground_surface_max_z',.1)
        self.route_filter=param('hide_offroute_structures',False)
        self.route_half_width=param('route_corridor_half_width',2.)
        if not math.isfinite(self.route_half_width) or self.route_half_width<=0:raise ValueError('Invalid route corridor width')
        self.route_snapshot=None;self.hidden_offroute_structures=0
        self.show_predictions=param('show_predictions',True)
        self.prediction_horizon=param('prediction_horizon',1.5)
        self.prediction_step=param('prediction_step',.15)
        if not (.1<=self.prediction_horizon<=3. and .05<=self.prediction_step<=self.prediction_horizon):raise ValueError('Invalid prediction horizon/step')
        self.tracker=ObstacleTracker(min_hits=param('confirmation_frames',2),
                                    max_age=param('track_max_age',.25),gate=param('association_distance',1.8))
        if self.tracker.min_hits<1 or self.tracker.max_age<=0 or self.tracker.gate<=0:
            raise ValueError('Invalid tracking settings')
        self.road_mask=None
        if self.suppress_low:
            try:
                folder=param('map_path','') or str(Path(get_package_share_directory('morai_navigation'))/'maps/katri')
                self.road_mask=RoadMask(folder)
            except (OSError,ValueError,LookupError) as error:
                self.get_logger().warning('Road display mask unavailable; retaining all candidates: '+str(error))
        self.previous_keys=set();self.retired={};self.suppressed_count=0
        if self.frame==self.base or not self.frame or not self.base:raise ValueError('Invalid map/vehicle frames')
        if not all(math.isfinite(v) and v>0 for v in (self.state_timeout,self.scan_timeout,self.display_max_age)):
            raise ValueError('Invalid timeout')
        self.buffer=Buffer(cache_time=Duration(seconds=3.))
        self.broadcaster=TransformBroadcaster(self) if self.publish_tf else None
        self.state=None;self.state_rx=0.;self.odom=None;self.odom_rx=0.;self.last_pose_time=None;self.pose_gaps=deque()
        self.objects=None;self.objects_rx=0.;self.objects_snapshot=None;self.map_id=None;self.map_fault=False
        self.input_lock=RLock();self.state_group=MutuallyExclusiveCallbackGroup();self.odom_group=MutuallyExclusiveCallbackGroup();self.objects_group=MutuallyExclusiveCallbackGroup()
        self.status='WAIT VEHICLE';self.count=0
        latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.boxes_pub=self.create_publisher(MarkerArray,'/map_scene/obstacles',latch)
        self.vehicle_pub=self.create_publisher(MarkerArray,'/map_scene/vehicle',latch)
        self.status_pub=self.create_publisher(DiagnosticArray,'/map_scene/status',10)
        self.canonical_pub=self.create_publisher(TrackedObstacles,'/perception/planning_obstacles',latch)
        self.canonical_message=None
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_state,1,callback_group=self.state_group)
        self.create_subscription(Odometry,'/localization/kinematic_state',self.on_odom,256,callback_group=self.odom_group)
        self.create_subscription(LidarObstacles,'/perception/lidar_obstacles',self.on_objects,1,callback_group=self.objects_group)
        self.create_subscription(RoutePlan,'/planning/route',self.on_route,latch)
        self.create_timer(.05,self.tick)

    def on_route(self,msg):
        # Missing/cleared/invalid route means show all structures, never assume
        # the unobserved route corridor is free. Snapshot is immutable to readers.
        snapshot=None
        if msg.header.frame_id==self.frame and 2<=len(msg.poses)<=20000:
            points=np.array([[p.pose.position.x,p.pose.position.y] for p in msg.poses],float)
            if np.isfinite(points).all() and all(not p.header.frame_id or p.header.frame_id==self.frame for p in msg.poses):
                snapshot=(int(msg.map_id),points)
        self.route_snapshot=snapshot

    def stamp_age(self,stamp):
        return self.get_clock().now().nanoseconds/1e9-(stamp.sec+stamp.nanosec/1e9)

    def health(self):
        with self.input_lock:return self._health()

    def _health(self):
        if self.map_fault:return 'MAP CHANGED: restart after map alignment'
        if self.state is None:return 'WAIT VEHICLE'
        if self.state.status!=CmdAndPoseVel.VALID:return 'VEHICLE INVALID: '+self.state.status_message
        if (time.monotonic()-self.state_rx>self.state_timeout
                or abs(self.stamp_age(self.state.header.stamp))>self.state_timeout):return 'VEHICLE STALE'
        if self.state.header.frame_id!=self.frame or self.state.child_frame_id!=self.base:
            return 'VEHICLE FRAME MISMATCH'
        return None

    def on_state(self,msg):
        with self.input_lock:self._on_state(msg)

    def _on_state(self,msg):
        self.state=msg;self.state_rx=time.monotonic()
        if msg.status==CmdAndPoseVel.VALID:
            if self.map_id is None:self.map_id=msg.map_id
            elif self.map_id!=msg.map_id:self.map_fault=True
        elif msg.status==CmdAndPoseVel.MAP_CHANGED:self.map_fault=True
        if self.map_fault:self.buffer.clear();self.pose_gaps.clear()

    def on_odom(self,msg):
        if self.health() is not None:return
        try:
            decode_state(msg)
            if msg.header.frame_id!=self.frame or msg.child_frame_id!=self.base:
                raise ValueError('Odometry frame mismatch')
            if abs(self.stamp_age(msg.header.stamp))>self.state_timeout:
                raise ValueError('Odometry stale')
            q=msg.pose.pose.orientation
            quaternion=normalized_quaternion((q.x,q.y,q.z,q.w))
            stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
            if stamp<=0:raise ValueError('Missing odometry time')
            if self.last_pose_time is not None:
                if stamp==self.last_pose_time:return
                # Retain old valid poses for delayed scans. Reject only times
                # inside an actual telemetry gap, rather than deleting history.
                with self.input_lock:
                    if stamp<self.last_pose_time:self.buffer.clear();self.pose_gaps.clear()
                    elif stamp-self.last_pose_time>self.state_timeout:self.pose_gaps.append((self.last_pose_time,stamp))
                    while self.pose_gaps and stamp-self.pose_gaps[0][1]>3.:self.pose_gaps.popleft()
            transform=TransformStamped();transform.header=msg.header;transform.child_frame_id=self.base
            p=msg.pose.pose.position;t=transform.transform.translation
            t.x,t.y,t.z=p.x,p.y,p.z
            r=transform.transform.rotation;r.x,r.y,r.z,r.w=map(float,quaternion)
            self.buffer.set_transform(transform,'vehicle_state_publisher')
            if self.broadcaster is not None:self.broadcaster.sendTransform(transform)
            self.odom=msg;self.odom_rx=time.monotonic();self.last_pose_time=stamp
        except ValueError:
            return

    def on_objects(self,msg):
        self.objects=msg;self.objects_rx=time.monotonic();self.objects_snapshot=(msg,self.objects_rx)
        requested=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        if msg.valid and self.last_pose_time is not None and 0<requested<=self.last_pose_time:
            self.tick()

    def clear(self,topic):
        array=MarkerArray();marker=Marker();marker.header.frame_id=self.frame;marker.action=Marker.DELETEALL
        array.markers.append(marker);topic.publish(array)

    def publish_vehicle(self,valid):
        if self.odom is None:self.clear(self.vehicle_pub);return
        array=MarkerArray();clear=Marker();clear.header.frame_id=self.frame;clear.action=Marker.DELETEALL;array.markers.append(clear)
        marker=Marker();marker.header=self.odom.header;marker.ns='vehicle';marker.id=0;marker.type=Marker.ARROW
        marker.pose=self.odom.pose.pose;marker.scale=Vector3(x=4.,y=1.2,z=1.2)
        marker.color.g=1. if valid else .3;marker.color.b=1. if valid else .3;marker.color.r=0. if valid else 1.;marker.color.a=1.
        array.markers.append(marker);self.vehicle_pub.publish(array)

    def measurements(self,msg,transform,retain_all=False):
        measurements=[];self.suppressed_count=0
        for obj in msg.objects:
            world=None;display_suppressed=False;ground_only=False
            if len(obj.support_points)>=2:
                local=np.array([[p.x,p.y,p.z] for p in obj.support_points],float)
                if self.suppress_low and (ground_surface_patch(local,getattr(self,'surface_ceiling',.1)) or far_flat_sheet(local)):
                    display_suppressed=True;ground_only=True
                    if not retain_all:self.suppressed_count+=1;continue
                t,r=transform.transform.translation,transform.transform.rotation
                world=apply_transform(local,(t.x,t.y,t.z),(r.x,r.y,r.z,r.w))
                center,size,q=fit_observed_box(world)
            else:
                r=obj.orientation
                center,size,q=global_box((obj.center.x,obj.center.y,obj.center.z),
                                         (obj.size.x,obj.size.y,obj.size.z),transform,(r.x,r.y,r.z,r.w))
            # Extended thin road/curb surfaces can overlap the map road buffer.
            # Suppress their visualization independently of that buffer; retain
            # compact low objects and the unchanged raw perception message.
            extended_flat = (obj.low_surface_candidate and size[2] <= .16
                             and (size[0] >= 3. or size[0]*size[1] >= 2.))
            outside_road = (self.suppress_low and obj.low_surface_candidate and not extended_flat
                            and self.road_mask is not None and world is not None
                            and not self.road_mask.intersects(world))
            if self.suppress_low and obj.low_surface_candidate and (extended_flat or outside_road):
                display_suppressed=True
                if not retain_all:self.suppressed_count+=1;continue
            yaw=2*math.atan2(q[2],q[3])
            structure=bool(world is not None and size[2]>=.4 and
                           ((size[0]>=5. and size[0]/max(size[1],.1)>=3.) or size[0]*size[1]>=12.))
            # Thin returns above the road are partial obstacle observations,
            # not pavement merely because only one LiDAR ring hit the object.
            low_near_vehicle_ground = (obj.center.z <= getattr(self,'surface_ceiling',.1))
            if len(obj.support_points)>=2:
                low_near_vehicle_ground = np.median(local[:,2])<=getattr(self,'surface_ceiling',.1)
            surface_only=bool(obj.low_surface_candidate or (size[2]<.35 and low_near_vehicle_ground))
            partial_observation=bool(size[2]<.35 and not surface_only)
            # center was fitted after applying the scan-time map<-ego transform.
            motion_center=center.copy()
            measurements.append({'motion_center':motion_center,'center':center,'size':size,'yaw':yaw,'support_points':world,
                                 'source_id':int(obj.id),'ground_only':ground_only,'display_suppressed':display_suppressed,
                                 'structure':structure,'surface_only':surface_only,'partial_observation':partial_observation,'id':int(obj.id),
                                 'observed_box':(center.copy(),size.copy(),yaw),
                                 'wall_segments':wall_segments(world) if world is not None and (structure or (size[0]>=1.5 and size[1]<=.6 and size[2]>=.7)) else None})
        return measurements

    def publish_canonical(self,tracks,stamp,reason=None):
        output=TrackedObstacles();output.header.frame_id=self.frame;output.header.stamp=stamp
        output.map_id=self.map_id if self.map_id is not None else -1
        output.valid=reason is None;output.status='OK' if reason is None else reason
        when=stamp.sec+stamp.nanosec/1e9
        if reason is None:
            for track in tracks:
                if track.get('ground_only') or when-track.get('last_seen',when)>.35:continue
                center,size,yaw,polygon,uncertainty,velocity,rate,partial=occupied_geometry(track)
                obj=TrackedObstacle();obj.id=int(track['id']);obj.source_id=int(track.get('source_id',0))
                obj.pose.position=Point(x=float(center[0]),y=float(center[1]),z=float(center[2]))
                obj.pose.orientation.z=math.sin(yaw/2);obj.pose.orientation.w=math.cos(yaw/2)
                obj.size=Vector3(x=float(size[0]),y=float(size[1]),z=float(size[2]))
                obj.velocity=Vector3(x=float(velocity[0]),y=float(velocity[1]),z=float(velocity[2]))
                support=track.get('support_points')
                if support is not None:obj.observed_points=[Point(x=float(p[0]),y=float(p[1]),z=float(p[2])) for p in support]
                obj.occupied_footprint=[Point(x=float(p[0]),y=float(p[1]),z=float(center[2]-size[2]/2)) for p in polygon]
                seen=float(track.get('last_seen',when));obj.last_observed_stamp.sec=int(seen);obj.last_observed_stamp.nanosec=int((seen-int(seen))*1e9)
                obj.uncertainty_m=float(uncertainty);obj.velocity_uncertainty_mps=float(rate)
                obj.turn_rate_rps=float(track.get('turn_rate',0.)) if track.get('motion_verified') else 0.
                obj.motion_verified=bool(track.get('motion_verified'));obj.partial_observation=partial
                obj.structure=bool(track.get('structure'));obj.surface_only=bool(track.get('surface_only'));obj.coasting=when-seen>.05
                output.objects.append(obj)
        self.canonical_message=output;self.canonical_pub.publish(output)

    def publish_tracks(self,tracks,stamp):
        array=MarkerArray();keys=set()
        if not hasattr(self,'static_walls'):self.static_walls=StaticWalls(getattr(self,'display_max_age',.8))
        wall_observations=[]
        when=stamp.sec+stamp.nanosec/1e9
        self.hidden_offroute_structures=0
        route=getattr(self,'route_snapshot',None)
        if (not getattr(self,'route_filter',False) or route is None
                or route[0]!=getattr(self,'map_id',None)):route=None
        def marker(track,kind,slot,namespace):
            m=Marker();m.header.frame_id=self.frame;m.header.stamp=stamp;m.ns=namespace
            m.id=track['id']*10+slot;m.type=kind;m.action=Marker.ADD;m.pose.orientation.w=1.
            keys.add((m.ns,m.id));array.markers.append(m);return m
        for track in tracks:
            if track.get('display_suppressed'):continue
            center,size,yaw=estimated_box(track)
            kind=track.get('display_kind','structure' if track.get('structure') else ('pillar' if track.get('pillar') else 'box'))
            if (route is not None and (track.get('structure') or kind=='structure')
                    and not intersects_route(center,size,yaw,route[1],self.route_half_width)):
                self.hidden_offroute_structures+=1;continue
            if track.get('surface_only') and not track.get('motion_verified') and track.get('support_points') is not None:
                # Low surfaces retain actual returns without inventing occupied
                # rectangular area across triangular/concave pavement corners.
                m=marker(track,Marker.POINTS,4,'low_surface_returns')
                m.scale.x=m.scale.y=.08
                m.color.r=.8;m.color.g=.65;m.color.b=.25;m.color.a=.8
                m.points=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in track['support_points']]
                continue
            fade=max(.35,1-track.get('observation_age',0)/getattr(self,'display_max_age',.8)) if track.get('coasting') else 1.
            cache=track.get('render_cache',{})
            def opacity(target):
                previous=cache.get('opacity',target)
                value=float(np.clip(target,previous-.1,previous+.1));cache['opacity']=value;return value
            if (kind=='structure' or track.get('structure') or self.static_walls.matches(track.get('wall_segments'),when)) and getattr(self,'outlines',True) and track.get('support_points') is not None:
                segments=track.get('wall_segments')
                if segments is None:segments=wall_segments(track['support_points'])
                if segments:
                    if not track.get('coasting'):
                        observed=track.get('last_seen',when)
                        wall_observations.extend((observed,segment) for segment in segments)
                else:
                    # No vertical wall evidence: show actual returns, never a
                    # completed blue wire cuboid derived from a moving box model.
                    m=marker(track,Marker.POINTS,5,'structure_observations')
                    m.scale.x=m.scale.y=.08;m.color.r=.2;m.color.g=.85;m.color.b=1.;m.color.a=.6*fade
                    m.points=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in track['support_points']]
                continue
            else:
                if not track.get('coasting'):cache['box']=(center.copy(),size.copy(),yaw,track['center'].copy())
                m=marker(track,Marker.CYLINDER if kind=='pillar' else Marker.CUBE,0,'tracked_obstacles')
                m.pose.position=Point(x=float(center[0]),y=float(center[1]),z=float(center[2]))
                m.pose.orientation.z=0. if kind=='pillar' else math.sin(yaw/2);m.pose.orientation.w=1. if kind=='pillar' else math.cos(yaw/2)
                m.scale=Vector3(x=max(.05,float(size[0])),y=max(.05,float(size[1])),z=max(.25 if track.get('partial_observation') or track.get('motion_verified') else .05,float(size[2])))
                if kind=='pillar':
                    diameter=max(.1,float(np.hypot(size[0],size[1])))
                    m.scale.x=m.scale.y=diameter
                m.color.r=1.;m.color.g=.3;m.color.a=opacity(.65*fade)
                if track.get('heading_uncertain'):m.color.r=m.color.g=m.color.b=.6
            if getattr(self,'show_predictions',False):
                path=forecast(track,getattr(self,'prediction_horizon',1.5),getattr(self,'prediction_step',.15),origin=center)
                if len(path)>=2:
                    line=marker(track,Marker.LINE_STRIP,3,'obstacle_predictions');line.scale.x=.08
                    line.color.r=.9;line.color.g=.35;line.color.b=1.;line.color.a=.85*fade
                    line.points=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in path]
            if self.labels:
                label=marker(track,Marker.TEXT_VIEW_FACING,2,'track_ids')
                label.pose.position=Point(x=float(center[0]),y=float(center[1]),z=float(center[2]+size[2]/2+.4))
                label.scale.z=.35;label.color.r=label.color.g=label.color.b=label.color.a=1.;label.text=f"#{track['id']}"+(' partial' if track.get('partial_observation') else '')+(' direction ?' if track.get('heading_uncertain') else '')
        canonical=getattr(self,'canonical_message',None)
        if canonical is not None and canonical.valid and getattr(self,'show_occupancy_outline',False):
            for obj in canonical.objects:
                line=marker({'id':obj.id},Marker.LINE_STRIP,6,'occupied_footprint');line.scale.x=.06
                line.color.r=1.;line.color.g=.65;line.color.a=.7
                line.points=list(obj.occupied_footprint)
                if line.points:line.points.append(line.points[0])
        for ident,a,b,z0,z1 in self.static_walls.update(wall_observations,when):
            m=marker({'id':ident},Marker.LINE_LIST,1,'structure_outlines');m.scale.x=.08
            m.color.r=.2;m.color.g=.85;m.color.b=1.;m.color.a=.9
            corners=[(a[0],a[1],z0),(b[0],b[1],z0),(b[0],b[1],z1),(a[0],a[1],z1)]
            for i,j in ((0,1),(1,2),(2,3),(3,0)):
                for k in (i,j):m.points.append(Point(x=float(corners[k][0]),y=float(corners[k][1]),z=float(corners[k][2])))
        for key in self.previous_keys-keys:self.retired[key]=10
        for key in list(self.retired):
            if key in keys:del self.retired[key];continue
            m=Marker();m.header.frame_id=self.frame;m.ns,m.id=key;m.action=Marker.DELETE;array.markers.append(m)
            self.retired[key]-=1
            if self.retired[key]<=0:del self.retired[key]
        self.previous_keys=keys;self.boxes_pub.publish(array)

    def tick(self):
        reason=self.health()
        if reason is None and (self.odom is None or time.monotonic()-self.odom_rx>self.state_timeout):
            reason='WAIT/STALE VEHICLE POSE'
        self.publish_vehicle(reason is None)
        snapshot=self.objects_snapshot
        msg,objects_rx=snapshot if snapshot is not None else (self.objects,self.objects_rx)
        if reason is None:
            if msg is None:reason='WAIT LIDAR'
            elif not msg.valid:reason='LIDAR INVALID: '+msg.status
            elif msg.header.frame_id!=self.base:reason='LIDAR FRAME MISMATCH'
            elif (time.monotonic()-objects_rx>self.scan_timeout
                  or abs(self.stamp_age(msg.header.stamp))>self.scan_timeout):reason='LIDAR STALE'
            elif len(msg.objects)>100:reason='OBJECT OVERLOAD'
        key=(msg.header.stamp.sec,msg.header.stamp.nanosec) if msg is not None else None
        if reason is None and key!=self.last_processed_key:
            processing_start=time.monotonic()
            try:
                requested=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
                with self.input_lock:in_gap=any(a<requested<b for a,b in self.pose_gaps)
                if in_gap:raise ValueError('vehicle pose telemetry gap at scan time')
                transform=self.buffer.lookup_transform(self.frame,self.base,Time.from_msg(msg.header.stamp))
                measurements=self.measurements(msg,transform,retain_all=True)
                when=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
                tracks=self.tracker.update(measurements,when) if self.tracking_enabled else measurements
                all_tracks=[self.tracker.display_item(t,when) for t in self.tracker.tracks.values()] if self.tracking_enabled else measurements
                self.publish_canonical(all_tracks,msg.header.stamp)
                self.publish_tracks(tracks,msg.header.stamp);self.count=len(tracks)
                self.was_cleared=False;self.last_processed_key=key
                self.processed_scans+=1;self.processing_ms=(time.monotonic()-processing_start)*1000
            except (TransformException,ValueError) as error:reason='POSE/TIME ALIGNMENT: '+str(error)
        coasting=False
        if reason is not None:
            stamp=msg.header.stamp if msg is not None else self.get_clock().now().to_msg()
            self.publish_canonical([],stamp,reason)
            transient=(reason=='LIDAR STALE' or reason.startswith((
                'POSE/TIME ALIGNMENT:','LIDAR INVALID: DESKEW_POSE',
                'LIDAR INVALID: GROUND_UNCERTAIN','LIDAR INVALID: STALE',
                'LIDAR INVALID: TF_UNAVAILABLE')))
            # Only visualization may coast. Raw invalid sensor messages remain
            # invalid, and vehicle/map/frame faults still clear immediately.
            if transient and self.health() is None and self.tracking_enabled:
                now=self.get_clock().now()
                tracks=self.tracker.preview(now.nanoseconds/1e9,self.display_max_age)
                if tracks:
                    self.publish_tracks(tracks,now.to_msg());self.count=len(tracks)
                    self.coasting_frames+=1;coasting=True
            if not coasting:
                self.count=0;self.last_processed_key=None
                if not self.was_cleared:
                    self.clear(self.boxes_pub);self.clear_events+=1;self.was_cleared=True
                self.previous_keys=set();self.retired={};self.tracker.reset()
                if hasattr(self,'static_walls'):self.static_walls.reset()
        self.status='OK' if reason is None else ('COASTING: '+reason if coasting else reason)
        report=DiagnosticStatus(name='map_obstacle_view',hardware_id='MORAI')
        report.level=DiagnosticStatus.OK if reason is None else DiagnosticStatus.WARN;report.message=self.status
        report.values=[KeyValue(key='objects',value=str(self.count)),KeyValue(key='map_id',value=str(self.map_id)),
                       KeyValue(key='hidden_low_surface_candidates',value=str(self.suppressed_count)),
                       KeyValue(key='hidden_offroute_structures',value=str(self.hidden_offroute_structures)),
                       KeyValue(key='static_wall_segments',value=str(len(self.static_walls.walls) if hasattr(self,'static_walls') else 0)),
                       KeyValue(key='tracking',value=str(self.tracking_enabled)),
                       KeyValue(key='coasting_frames',value=str(self.coasting_frames)),
                       KeyValue(key='clear_events',value=str(self.clear_events)),
                       KeyValue(key='processed_scans',value=str(self.processed_scans)),
                       KeyValue(key='scene_processing_ms',value=str(self.processing_ms)),
                       KeyValue(key='tracks_created',value=str(self.tracker.created)),
                       KeyValue(key='tracks_expired',value=str(self.tracker.expired)),
                       KeyValue(key='track_matches',value=str(self.tracker.matched)),
                       KeyValue(key='tracking_model',value='cartesian_kalman_coordinated_turn'),
                       KeyValue(key='motion_observation_frame',value=self.frame),
                       KeyValue(key='track_motion',value=json.dumps([{'id':t['id'],'speed_mps':round(float(np.linalg.norm(t['kf'][2:])),2),'size_m':[round(float(v),2) for v in t['size']],'world_speed_mps':round(float(t.get('world_motion_speed',0.)),2),'verified':bool(t.get('motion_verified')),'reason':t.get('motion_reason','new_track')} for t in self.tracker.tracks.values()])),
                       KeyValue(key='motion_gate_reasons',value=json.dumps(dict(Counter(t.get('motion_reason','new_track') for t in self.tracker.tracks.values())))),
                       KeyValue(key='motion_verified_tracks',value=str(sum(bool(t.get('motion_verified')) for t in self.tracker.tracks.values()))),
                       KeyValue(key='turning_tracks',value=str(sum(t.get('turn_confidence',0.)>=.5 and abs(t.get('turn_rate',0.))>.08 for t in self.tracker.tracks.values()))),
                       KeyValue(key='shadow_suppressed_tracks',value=str(sum(bool(t.get('shadow_suppressed')) for t in self.tracker.tracks.values()))),
                       KeyValue(key='heading_policy',value='evidence_stop_hysteresis'),
                       KeyValue(key='uncertain_heading_tracks',value=str(sum(bool(t.get('heading_uncertain')) for t in self.tracker.tracks.values()))),
                       KeyValue(key='stopped_tracks',value=str(sum(t.get('motion_state')=='stopped' for t in self.tracker.tracks.values()))),
                       KeyValue(key='trajectory_heading_tracks',value=str(sum(t.get('heading_source')=='shape+trajectory' for t in self.tracker.tracks.values())))]
        output=DiagnosticArray();output.header.stamp=self.get_clock().now().to_msg();output.status=[report];self.status_pub.publish(output)


def main(args=None):
    rclpy.init(args=args,signal_handler_options=SignalHandlerOptions.NO);node=None;executor=None
    try:
        stopping=[]
        old_handler=signal.signal(signal.SIGINT,lambda *_:stopping.append(True))
        node=MapObstacleView();executor=make_single_executor();executor.add_node(node)
        try:
            while rclpy.ok() and not stopping:executor.spin_once(timeout_sec=.1)
        finally:signal.signal(signal.SIGINT,old_handler)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        if executor is not None:executor.shutdown()
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
