"""Manual-driving lattice inspection adapter. Publishes visualization only."""
from morai_common.obstacle_age import age_limit, age_stop_enabled, receive_expired, retain_observation

import json
import math
import time
from pathlib import Path
import numpy as np
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point,PoseStamped
from nav_msgs.msg import Path as RosPath
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup,ReentrantCallbackGroup
from rclpy.qos import QoSProfile,DurabilityPolicy,ReliabilityPolicy
from rclpy.duration import Duration
from std_msgs.msg import String
from visualization_msgs.msg import Marker,MarkerArray
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,RoutePlan,TrackedObstacles,LidarObstacles
from tf2_ros import TransformException
from morai_common.occupancy import decode_occupancy,stamp_seconds
from .common import parameter,fresh_state,run
from .lattice_inspection import InspectionConfig,inspect_candidates,make_reference
from .inspection_road import InspectionRoadMap
from .scan_obstacle_buffer import ScanObstacleBuffer


COLORS={'YELLOW':(1.,.9,0.),'RED':(.95,.08,.08),'BLUE':(.08,.4,1.)}


class LatticeInspector(Node):
    def __init__(self,input_mailbox=None):
        super().__init__('lattice_inspector')
        self.input_mailbox=input_mailbox
        self.input_group=MutuallyExclusiveCallbackGroup() if input_mailbox is not None else None
        self.frame=parameter(self,'frame_id','mgeo_local')
        self.obstacle_age_stop_enabled=parameter(self,'obstacle_age_stop_enabled',True)
        self.state_timeout=parameter(self,'state_timeout',.3);self.obstacle_timeout=parameter(self,'obstacle_timeout',.5)
        self.period=parameter(self,'update_period_s',.1)
        self.show_occupancy_outline=parameter(self,'show_occupancy_outline',False)
        self.execution_path_color_authority=parameter(self,'execution_path_color_authority',False)
        self.prefer_global_path=parameter(self,'prefer_global_path',True)
        if not all(math.isfinite(x) and x>0 for x in (self.state_timeout,self.obstacle_timeout,self.period)):
            raise ValueError('Invalid inspection timing')
        fields={'avoidance_continuity_enabled':False,'avoidance_road_margin_m':0.,'smooth_global_return_enabled':False,'return_lateral_acceleration_mps2':1.5,'return_curvature_ratio':.98,'candidate_count':7,'candidate_spacing_m':1.3,'minimum_horizon_m':35.,'maximum_horizon_m':35.,
                'horizon_time_s':3.,'switch_improvement':.75,'global_entry_distance_m':.5,'global_entry_heading_rad':.25,'transition':16.,'outer_candidate_transition_scale':1.,'step':.25,'margin':.25,
                'front':3.5,'rear':1.2,'half_width':1.05,'wheelbase':2.7,'max_steer_deg':36.25,
                'steering_command_limit':1.,'max_curvature':.13,
                'fixed_cruise_speed':False,'continuous_polygon_sweep':True}
        self.cfg=InspectionConfig(**{k:parameter(self,k,v) for k,v in fields.items()});self.cfg.validate()
        self.min_height=parameter(self,'obstacle_min_height_above_base',.1)
        self.max_height=parameter(self,'obstacle_max_height_above_base',2.1)
        if not all(math.isfinite(v) for v in (self.min_height,self.max_height)) or self.min_height>=self.max_height:
            raise ValueError('Invalid obstacle height range')
        folder=parameter(self,'map_path','') or str(Path(get_package_share_directory('morai_navigation'))/'maps/katri')
        try:rows=json.loads((Path(folder)/'link_set.json').read_text())
        except (OSError,ValueError) as error:
            self.get_logger().warning('Road check NOT_PERFORMED: '+str(error));rows=[]
        self.map_rows=rows;self.roadmap=InspectionRoadMap(rows)
        self.state=None;self.state_rx=0.;self.objects=None;self.objects_rx=0.;self.route=None;self.route_error=None
        self.reference=None;self.previous=None;self.progress=None;self.last_pose=None;self.last_report=None;self.last_log=0.
        self.route_links=();self.last_road_check=None
        self.selection_context=None
        self.scan_buffer=ScanObstacleBuffer(self.frame,cache_geometry=True);self.raw=None;self.raw_rx=0.;self.effective_obstacle_stamp=None
        latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.markers=self.create_publisher(MarkerArray,'/planning/lattice_candidates',latch)
        self.reference_pub=self.create_publisher(RosPath,'/planning/lattice_reference',latch)
        self.selected_pub=self.create_publisher(RosPath,'/planning/lattice_selected',latch)
        self.status_pub=self.create_publisher(String,'/planning/decision_status',latch)
        def subscribe(kind,topic,key,callback,qos):
            receive=(lambda msg:self.input_mailbox.put(key,msg)) if self.input_mailbox is not None else callback
            self.create_subscription(kind,topic,receive,qos,callback_group=self.input_group)
        subscribe(CmdAndPoseVel,'/vehicle/state','state',self.on_state,1)
        subscribe(RoutePlan,'/planning/route','route',self.on_route,latch)
        latest=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        subscribe(TrackedObstacles,'/perception/planning_obstacles','objects',self.on_obstacles,latest)
        subscribe(LidarObstacles,'/perception/lidar_obstacles','raw',self.on_raw,latest)
        subscribe(Odometry,'/localization/kinematic_state','pose',self.scan_buffer.add_pose,1)
        self.create_timer(self.period,self.tick)
        self.get_logger().info('Lattice stage 1: MANUAL DRIVING, visualization/advisory only; no control publishers')

    def on_state(self,msg):
        if self.state is not None and msg.map_id!=self.state.map_id:
            self.route=None;self.reference=None;self.route_links=();self.route_error=None;self.previous=None;self.progress=None
            self.scan_buffer.clear();self.raw=None
        self.state=msg;self.state_rx=time.monotonic()
        sel=getattr(self,'selector',None)
        if (sel is not None and getattr(sel,'junction_merges',())
                and abs(float(msg.twist.linear.x))<=.45 and len(sel.reference)>=3):
            px,py=float(msg.pose.position.x),float(msg.pose.position.y)
            ri=int(np.argmin(np.linalg.norm(sel.reference-np.array([px,py]),axis=1)))
            st_s=float(sel.arc[ri])
            for jm in sel.junction_merges:
                m_st=jm['merge_station'];y_st=jm.get('yield_station',max(0.,m_st-10.))
                if y_st-8.5<=st_s<=min(m_st-1.0,y_st+3.0):
                    sel._junction_stop_state[(jm['node'],round(m_st,1))]={'done':True}

    def on_obstacles(self,msg):
        if self.objects is not None and stamp_seconds(msg.header.stamp)<stamp_seconds(self.objects.header.stamp):return
        retained=retain_observation(self,self.objects,msg)
        if retained is not msg:return
        self.objects=msg;self.objects_rx=time.monotonic()

    def on_raw(self,msg):
        retained=retain_observation(self,self.raw,msg)
        if retained is not msg:return
        self.raw=msg;self.raw_rx=time.monotonic()

    def obstacle_snapshot(self,now):
        canonical_error=None;canonical=None
        if (self.raw is not None and not receive_expired(self,self.raw_rx,self.obstacle_timeout) and not self.raw.valid
                and (self.objects is None or stamp_seconds(self.raw.header.stamp)>=stamp_seconds(self.objects.header.stamp))):
            raise ValueError('Raw obstacle input invalid: '+self.raw.status)
        if self.raw is not None and not receive_expired(self,self.raw_rx,self.obstacle_timeout):
            try:
                objects=self.scan_buffer.decode(self.raw,now,age_limit(self,self.obstacle_timeout))
                self.effective_obstacle_stamp=self.raw.header.stamp
                scan_time = stamp_seconds(self.effective_obstacle_stamp)
                self.scan_buffer.motion.update(objects, scan_time, now - scan_time, self.state.map_id)
                return objects,'FRESH_SCAN_OCCUPANCY',None
            except (ValueError,TransformException) as error:canonical_error=str(error)
        try:
            if self.objects is None or receive_expired(self,self.objects_rx,self.obstacle_timeout):raise ValueError('Tracked obstacle input missing/stale')
            canonical,_=decode_occupancy(self.objects,now,self.frame,self.state.map_id,age_limit(self,self.obstacle_timeout))
        except ValueError as error:canonical_error=str(error)
        if canonical is not None:
            self.effective_obstacle_stamp=self.objects.header.stamp
            return canonical,'TRACKED_OCCUPANCY',canonical_error
        raise ValueError(canonical_error)

    def on_route(self,msg):
        self.route=msg;self.reference=None;self.route_links=();self.route_error=None;self.previous=None;self.progress=None
        if not msg.poses:return  # An explicitly cleared route restores heading mode.
        try:
            if msg.header.frame_id!=self.frame or msg.map_id<0:raise ValueError('Global path frame/map invalid')
            if any(p.header.frame_id and p.header.frame_id!=self.frame for p in msg.poses):raise ValueError('Global path pose frame mismatch')
            if not 3<=len(msg.poses)<=50000:raise ValueError('Global path point count invalid')
            points=np.array([[p.pose.position.x,p.pose.position.y] for p in msg.poses],float)
            step=np.linalg.norm(np.diff(points,axis=0),axis=1)
            if not np.isfinite(points).all() or np.any(step<1e-5) or step.max()>3.:raise ValueError('Global path disconnected/nonfinite')
            self.reference=points;self.route_links=tuple(msg.link_ids)
        except ValueError as error:self.route_error=str(error)

    def path_message(self,xy,yaw,stamp):
        message=RosPath();message.header.frame_id=self.frame;message.header.stamp=stamp
        for point,angle in zip(xy,yaw):
            pose=PoseStamped();pose.header=message.header
            pose.pose.position=Point(x=float(point[0]),y=float(point[1]),z=float(self.state.pose.position.z+.3))
            pose.pose.orientation.z=math.sin(angle/2);pose.pose.orientation.w=math.cos(angle/2);message.poses.append(pose)
        return message

    def choose_reference(self,pose,horizon):
        if (self.prefer_global_path and self.reference is not None and self.route is not None
                and self.state is not None and self.route.map_id==self.state.map_id):
            return self.reference,self.route_links,'GLOBAL_PATH',self.progress,{'basis':'USER_DESTINATION_ROUTE'}
        try:
            reference,links,metadata=self.roadmap.local_reference(pose,horizon)
            return reference,links,'MAP_LOCAL',None,metadata
        except (ValueError,AttributeError) as error:
            return None,(),'TEMPORARY_HEADING',None,{'map_reference_unavailable':str(error)}

    def publish(self,result,stamp,objects,road_check,error=None):
        array=MarkerArray();clear=Marker();clear.header.frame_id=self.frame;clear.header.stamp=stamp
        clear.action=Marker.DELETEALL;array.markers.append(clear)
        reference=RosPath();reference.header.frame_id=self.frame;reference.header.stamp=stamp
        selected=RosPath();selected.header=reference.header
        report=dict(stage=1,advisory_only=getattr(self,'advisory_only',True),frame_id=self.frame,input_valid=False,status=error or 'WAITING_FOR_INPUT',
                    reference_source='NONE',total_count=0,yellow_count=0,red_count=0,blue_count=0,
                    selected_index=None,selection_reason=error or 'No valid vehicle state',safe_path_exists=False,
                    avoidance_available=False,road_check=road_check,road_check_performed=False,validation_complete=False,candidates=[])
        def marker(namespace,ident,kind,color,width):
            m=Marker();m.header=reference.header;m.ns=namespace;m.id=ident;m.type=kind;m.action=Marker.ADD
            m.pose.orientation.w=1.;m.color.r,m.color.g,m.color.b=color;m.color.a=1.;m.scale.x=width
            m.lifetime=Duration(seconds=max(.5,3*self.period)).to_msg();array.markers.append(m);return m
        if result is not None:
            ref=result['reference'];reference=self.path_message(ref['xy'],ref['yaw'],stamp)
            report.update({k:v for k,v in result.items() if k not in ('reference','paths')})
            report.update(reference_source=ref['source'],horizon_m=ref['horizon_m'],road_check=road_check,
                          total_count=len(result['paths']),vehicle_speed_mps=float(self.state.twist.linear.x),
                          obstacle_count=len(objects),obstacle_age_s=(stamp_seconds(stamp)-stamp_seconds(self.effective_obstacle_stamp)) if self.effective_obstacle_stamp else None)
            for path in result['paths']:
                is_selected=path['index']==result['selected_index']
                display_state=('YELLOW'if self.execution_path_color_authority and path['state']=='BLUE'else path['state'])
                color=COLORS[display_state]
                line=marker('lattice_candidates',path['index'],Marker.LINE_STRIP,color,.28 if is_selected else .11)
                line.points=[Point(x=float(p[0]),y=float(p[1]),z=float(self.state.pose.position.z+.3)) for p in path['xy']]
                if is_selected and not self.execution_path_color_authority:selected=self.path_message(path['xy'],path['yaw'],stamp)
                label=marker('lattice_candidate_labels',path['index'],Marker.TEXT_VIEW_FACING,color,.1)
                label.pose.position=Point(x=line.points[-1].x,y=line.points[-1].y,z=line.points[-1].z+.5);label.scale.z=.3
                label.text=f"{path['index']}: {display_state}"+((' PROPOSED'if self.execution_path_color_authority else ' SELECTED')if is_selected else '')
                if path['blocking_obstacle_ids']:label.text+='\nOBSTACLE '+','.join(map(str,path['blocking_obstacle_ids'][:5]))
                elif path['reasons']:label.text+='\n'+path['reasons'][0]
                if path.get('first_collision_distance_m') is not None:label.text+=f" at {path['first_collision_distance_m']:.1f}m"
                report[display_state.lower()+'_count']+=1
                item={k:v for k,v in path.items() if k not in ('xy','yaw')}
                item['display_state']=display_state
                if self.execution_path_color_authority:
                    item['planner_state']=path['state'];item['state']=display_state
                if not math.isfinite(item['clearance_lower_bound_m']):item['clearance_lower_bound_m']=None
                report['candidates'].append(item)
            ref_line=marker('lattice_reference',0,Marker.LINE_STRIP,(1.,1.,1.) if ref['source']=='GLOBAL_PATH' else (0.,1.,1.),.06)
            ref_line.points=[p.pose.position for p in reference.poses]
            for i,ob in enumerate(objects if self.show_occupancy_outline else ()):
                poly=ob.get('polygon')
                if poly is None:continue
                line=marker('lattice_checked_occupancy',i,Marker.LINE_STRIP,(1.,.65,.1),.05)
                line.points=[Point(x=float(x),y=float(y),z=float(self.state.pose.position.z+.2)) for x,y in poly]
                line.points.append(line.points[0])
            label=marker('lattice_inspection_status',0,Marker.TEXT_VIEW_FACING,(1.,1.,1.),.1)
            p=self.state.pose.position;label.pose.position=Point(x=p.x,y=p.y,z=p.z+2.5);label.scale.z=.45
            label.text=f"STAGE 1 / MANUAL\n{report['status']} [{report['reference_source']}]\nY:{report['yellow_count']} R:{report['red_count']} B:{report['blue_count']} selected:{report['selected_index']}\nOBS:{report['obstacle_count']} length:{report['horizon_m']:.0f}m"
            if report.get('execution_state'):
                label.text=label.text.replace('STAGE 1 / MANUAL','GLOBAL / LOCAL FOLLOW')
                label.text+='\n'+report['execution_state']+': '+str(report.get('execution_reason',''))
            if report.get('current_occupancy_warning'):
                label.text+='\nCURRENT AREA WARNING: '+','.join(map(str,report['current_occupancy_obstacle_ids'][:8]))
        from morai_common.marker_updates import incremental_markers
        self._display_keys=incremental_markers(array,getattr(self,"_display_keys",None))
        self.last_report=report
        self.markers.publish(array);self.reference_pub.publish(reference);self.selected_pub.publish(selected)
        self.status_pub.publish(String(data=json.dumps(report,allow_nan=False)))
        now=time.monotonic()
        if now-self.last_log>=2.:
            self.get_logger().info(f"{report['status']} {report['reference_source']}: Y={report['yellow_count']} R={report['red_count']} B={report['blue_count']} selected={report['selected_index']} / {road_check}")
            self.last_log=now

    def drain_inputs(self):
        if self.input_mailbox is not None:
            callbacks={'state':self.on_state,'route':self.on_route,'objects':self.on_obstacles,'raw':self.on_raw,'pose':self.scan_buffer.add_pose}
            for _,key,msg,received in self.input_mailbox.take():
                callbacks[key](msg)
                if key in ('state','objects','raw'):setattr(self,key+'_rx',received)

    def filter_height_objects(self,objects,pose,z):
        out=[]
        for o in objects:
            cz,sz=float(o['center'][2]),float(o['size'][2])
            if not (cz-sz/2<=z+self.max_height and cz+sz/2>=z+self.min_height):
                continue
            if sz<.045 and cz+sz/2<z+.26 and np.linalg.norm(np.asarray(o.get('velocity',[0.,0.]))[:2])<.3:
                if float(np.linalg.norm(np.asarray(o['center'])[:2]-pose[:2]))>8.:
                    continue
            out.append(o)
        return out

    def tick(self):
        self.drain_inputs()
        start=time.monotonic();stamp=self.get_clock().now().to_msg()
        try:
            pose=np.array(fresh_state(self,self.state,self.state_rx,self.frame,self.state_timeout))
            if self.last_pose is not None:
                previous,when=self.last_pose
                batch_slack=.25 if abs(pose[3])>13. else 0.
                if np.linalg.norm(pose[:2]-previous[:2])>max(2.,abs(pose[3])*(max(0.,start-when)+batch_slack)+1.):
                    self.previous=None;self.progress=None
            self.last_pose=(pose.copy(),start)
        except ValueError as error:
            self.previous=None;self.publish(None,stamp,[],'NOT_PERFORMED: vehicle state unavailable',str(error));return
        objects=[];error=None
        self.effective_obstacle_stamp=None
        obstacle_source='UNAVAILABLE';obstacle_warning=None
        try:
            objects,obstacle_source,obstacle_warning=self.obstacle_snapshot(stamp_seconds(stamp))
            z=self.state.pose.position.z
            objects=self.filter_height_objects(objects,pose,z)
        except (ValueError,TransformException) as failure:error=str(failure)
        horizon=float(np.clip(abs(pose[3])*self.cfg.horizon_time_s,self.cfg.minimum_horizon_m,self.cfg.maximum_horizon_m))
        if objects and not getattr(self.cfg,'highway_mode',False):
            cull_r=max(58.,horizon+20.)
            objects=[o for o in objects if float(np.linalg.norm(np.asarray(o['center'])[:2]-pose[:2]))
                     -.5*float(np.hypot(o['size'][0],o['size'][1]))
                     -5.*float(np.linalg.norm(np.asarray(o.get('velocity',[0.,0.]))[:2]))<=cull_r]
        reference,links,source,progress,metadata=self.choose_reference(pose,horizon)
        context=(source,links[0] if links else None)
        if context!=self.selection_context:self.previous=None;self.selection_context=context
        road=None;road_check='NOT_USED_FOR_COLOR: detected obstacle occupancy only'
        if road_check!=self.last_road_check:
            self.get_logger().info(road_check)
            self.last_road_check=road_check
        result=inspect_candidates(pose,objects,self.cfg,reference,road,self.previous,progress,error,source)
        # Keep classification evidence frozen: the automatic adapter can ingest
        # a newer scan during its final execution recheck. Its timestamp must
        # not be presented as the scan that colored these seven candidates.
        def evidence(message):
            if message is None:return None
            t=stamp_seconds(message.header.stamp)
            return dict(stamp_s=t,frame_id=message.header.frame_id,age_at_classification_s=stamp_seconds(stamp)-t,
                        valid=bool(message.valid) if hasattr(message,'valid') else None,
                        object_count=len(message.objects) if hasattr(message,'objects') else None)
        result['classification_inputs']=dict(state=evidence(self.state),raw=evidence(self.raw),tracked=evidence(self.objects),
            effective_obstacle_stamp_s=stamp_seconds(self.effective_obstacle_stamp) if self.effective_obstacle_stamp else None,
            frame_id=self.frame,map_id=self.state.map_id,pose_m_rad_mps=pose.tolist())
        result['collision_policy']=dict(front_m=self.cfg.front,rear_m=self.cfg.rear,half_width_m=self.cfg.half_width,
            vehicle_margin_m=self.cfg.margin,sampling_step_m=self.cfg.step,
            static_polygon_sweep='CONTINUOUS_BODY_HULL_WITH_ROTATION_AND_CENTER_ARC_BOUND' if self.cfg.continuous_polygon_sweep else 'LEGACY_SAMPLED_AXIS_PADDING',
            moving_obstacle_sweep='LEGACY_PREDICTED_SAMPLED_AXIS_PADDING',
            red_meaning='DETECTED_OBSTACLE_IN_NEW_SWEPT_AREA',execution_checks='FULL_BODY_ROAD_ENTRY_CURVATURE_FRESH_INPUTS')
        result['reference_metadata']=metadata
        result['obstacle_source']=obstacle_source;result['obstacle_warning']=obstacle_warning
        finished=self.get_clock().now().to_msg()
        if result['input_valid'] and (stamp_seconds(finished)-stamp_seconds(self.state.header.stamp)>self.state_timeout
                or self.effective_obstacle_stamp is None or stamp_seconds(finished)-stamp_seconds(self.effective_obstacle_stamp)>self.obstacle_timeout):
            if self.input_mailbox is not None:
                result['planning_snapshot_aged']=True  # Execution must revalidate against fresh inputs.
            else:
                result['paths']=[]
                result.update(input_valid=False,status='INPUT_UNAVAILABLE',selected_index=None,safe_path_exists=False,
                              selection_reason='Input aged during calculation',candidate_available=False,avoidance_available=False,validation_complete=False)
        result['processing_ms']=(time.monotonic()-start)*1000.
        self.previous=result['selected_index'] if result['input_valid'] else None
        self.progress=result['reference']['station'] if result['reference']['source']=='GLOBAL_PATH' else None
        self.publish(result,finished,objects,road_check)


def main(args=None):run(LatticeInspector,args)
