"""PointCloud2 subscriber -> geometric obstacle candidates and RViz boxes."""
from dataclasses import asdict
import copy
import time
import signal
from threading import Event, Thread, current_thread, Lock
from collections import deque

import numpy as np
import rclpy
from morai_common.executor import make_single_executor
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Point, Vector3
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.time import Time
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener
from vehicle_state_interface_msgs.msg import LidarObstacle, LidarObstacles
from visualization_msgs.msg import Marker, MarkerArray

from .detection_core import Config, Result, apply_transform, detect
from .motion_compensation import PoseHistory


class LidarObstacleDetector(Node):
    """Operate in a vehicle frame; never emit vehicle control commands."""

    def __init__(self):
        super().__init__('lidar_obstacle_detector')
        descriptor=ParameterDescriptor(read_only=True)
        def param(name,default):return self.declare_parameter(name,default,descriptor).value
        self.cfg=Config(**{k:param(k,v) for k,v in asdict(Config()).items()});self.cfg.validate()
        self.frame=param('target_frame','base_link')
        self.deskew_enabled=param('deskew_enabled',False)
        self.pose_max_gap=param('deskew_max_pose_gap_s',.15)
        if not np.isfinite(self.pose_max_gap) or not 0<self.pose_max_gap<=.3:
            raise ValueError('deskew_max_pose_gap_s must be in (0,0.3]')
        self.poses=PoseHistory(max_gap=self.pose_max_gap)
        self.pose_wait_timeout=max(.2,self.pose_max_gap)
        self.deskew_status='DISABLED'
        self.point_time_span=0.
        self.pose_lag=None
        self.compensated_scans=0
        self.waiting_scans=0
        self.pose_gap_since=None;self.pose_gap_waits=0;self.last_valid_scan_stamp=None
        self.odom_group=MutuallyExclusiveCallbackGroup();self.cloud_group=MutuallyExclusiveCallbackGroup()
        # This is interpolation history, not a latest-only control input.
        # Preserve the publisher's catch-up burst while cloud work is busy.
        self.create_subscription(Odometry,'/localization/kinematic_state',self.on_odom,256,callback_group=self.odom_group)
        self.timeout=param('stale_timeout',0.5)
        self.rate=param('process_hz',10.0)
        input_topic=param('input_topic','/velodyne_points')
        if not self.frame or not np.isfinite(self.timeout) or self.timeout<=0:
            raise ValueError('Invalid target_frame or stale_timeout')
        if not np.isfinite(self.rate) or not 0<self.rate<=50:raise ValueError('process_hz must be in (0,50]')
        sensor=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        latch=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.objects_pub=self.create_publisher(LidarObstacles,'/perception/lidar_obstacles',10)
        self.markers_pub=self.create_publisher(MarkerArray,'/lidar/obstacle_markers',latch)
        self.filtered_pub=self.create_publisher(PointCloud2,'/lidar/filtered_points',sensor)
        self.ground_pub=self.create_publisher(PointCloud2,'/lidar/ground_points',sensor)
        self.points_pub=self.create_publisher(PointCloud2,'/lidar/obstacle_points',sensor)
        self.diag_pub=self.create_publisher(DiagnosticArray,'/lidar/status',10)
        self.buffer=Buffer(cache_time=Duration(seconds=3.))
        self.listener=TransformListener(self.buffer,self)
        self.latest=None;self.received=None;self.input_snapshot=None;self.processed_key=None
        self.scan_lock=Lock();self.pending_scans=deque(maxlen=3)
        self.pose_ready_selections=0
        self.last_status='WAITING_FOR_LIDAR';self.last_count=0;self.last_processing_ms=0.;self.last_publish_ms=0.;self.stage_ms={}
        self.last_invalid=None
        self.processing_requested=Event();self.processing_stop=Event();self.processing_worker=None;self.processing_error=None
        self.create_subscription(PointCloud2,input_topic,self.on_cloud,sensor,callback_group=self.cloud_group)
        self.create_timer(1./self.rate,self.processing_requested.set)
        self.create_timer(.5,self.diagnostics)
        self.get_logger().info(input_topic+' -> /perception/lidar_obstacles; no control output')

    def start_processing(self):
        if self.processing_worker is not None:return
        self.processing_stop.clear()
        self.processing_worker=Thread(target=self.processing_loop,name='lidar-processing',daemon=True)
        self.processing_worker.start()

    def processing_loop(self):
        next_allowed=0.
        while not self.processing_stop.is_set():
            if not self.processing_requested.wait(.5):continue
            self.processing_requested.clear()
            if self.processing_stop.wait(max(0.,next_allowed-time.monotonic())):break
            before=time.monotonic()
            waiting=self.waiting_scans
            try:
                result=self.tick()
                # An odometry wake-up that finds the already processed scan must
                # not postpone the next cloud by another complete period.
                # Invalid heartbeat output still consumes the normal budget.
                next_allowed=time.monotonic() if result is False else before+1./self.rate
                # A pose wait is not a processed scan. Incoming odometry or
                # a new scan wakes it; do not poll full cloud decoding.
                if self.waiting_scans>waiting:
                    next_allowed=time.monotonic()
            except Exception as error:
                self.processing_error=error;self.processing_stop.set()
                self.get_logger().error('Processing worker failed: '+str(error));return

    def stop_processing(self):
        self.processing_stop.set();self.processing_requested.set()
        worker=self.processing_worker
        if worker is not None and worker is not current_thread():worker.join(timeout=5.)
        self.processing_worker=None

    def destroy_node(self):
        self.stop_processing()
        return super().destroy_node()

    def on_odom(self,msg):
        if msg.child_frame_id!=self.frame:return
        p=msg.pose.pose.position;q=msg.pose.pose.orientation
        self.poses.add(msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,
                       (p.x,p.y,p.z),(q.x,q.y,q.z,q.w),msg.header.frame_id,msg.child_frame_id)
        self.processing_requested.set()

    def on_cloud(self,msg):
        self.latest=msg;self.received=time.monotonic();self.input_snapshot=(msg,self.received)
        with self.scan_lock:self.pending_scans.append(self.input_snapshot)
        self.processing_requested.set()

    def scan_time_bounds(self,msg):
        if msg.point_step<=0 or msg.row_step<msg.point_step*msg.width or len(msg.data)<msg.row_step*msg.height:
            raise ValueError('INVALID_CLOUD_LAYOUT')
        times=point_cloud2.read_points(msg,field_names=('time',),skip_nans=False)['time'].reshape(-1)
        if not len(times):return np.array([0.,0.])
        if not np.isfinite(times).all():raise ValueError('INVALID_POINT_TIMES')
        low,high=float(times.min()),float(times.max())
        if high-low>.2 or max(abs(low),abs(high))>.25:raise ValueError('INVALID_SCAN_DURATION')
        return np.array([min(0.,low),max(0.,high)])

    def pose_ready_snapshot(self):
        """Newest covered scan, never extrapolate or relabel an older scan.

        Three bounded snapshots prevent a newer not-yet-covered scan from
        displacing a ready one. Invalid inputs and pose gaps still fail closed.
        Only time bounds are read while waiting, not XYZ decoding/detection.
        """
        latest=self.input_snapshot
        if not self.deskew_enabled:return latest
        with self.scan_lock:pending=tuple(self.pending_scans)
        now=self.get_clock().now().nanoseconds/1e9;received_now=time.monotonic()
        for candidate in reversed(pending):
            msg,received=candidate
            key=(msg.header.frame_id,msg.header.stamp.sec,msg.header.stamp.nanosec)
            if self.processed_key is not None and key[0]==self.processed_key[0] and key[1:]<=self.processed_key[1:]:continue
            stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
            if candidate is latest and (stamp<=0 or abs(now-stamp)>self.timeout):return latest
            if not 0<=now-stamp<=self.timeout or received_now-received>self.timeout:continue
            try:
                bounds=self.scan_time_bounds(msg)
                self.poses.interpolate(stamp+bounds)
            except ValueError as error:
                if str(error)=='POSE_COVERAGE':continue
                return latest
            except (AssertionError,KeyError,TypeError,IndexError):return latest
            if candidate is not latest:self.pose_ready_selections+=1
            return candidate
        return latest

    def header(self):
        header=Header();header.frame_id=self.frame
        if self.latest is not None:header.stamp=self.latest.header.stamp
        return header

    def scan_age(self):
        if self.latest is None:return None
        stamp=self.latest.header.stamp.sec+self.latest.header.stamp.nanosec/1e9
        return self.get_clock().now().nanoseconds/1e9-stamp

    def invalid(self,reason,header=None):
        self.last_valid_scan_stamp=None
        self.last_status=reason
        # Heartbeat invalid outputs retain the scan timestamp and clear old boxes.
        self.publish(Result(status=reason,input_count=self.last_count),self.header() if header is None else header)
        if reason!=self.last_invalid:
            self.get_logger().warning(reason);self.last_invalid=reason

    def wait_for_pose_gap(self,age):
        """Wait briefly for a covered scan without publishing old data anew.

        Only a still-fresh valid observation can bridge a transient gap. The
        episode deadline does not restart when another faulty scan arrives.
        Existing downstream source-age guards continue to run unchanged.
        """
        now=time.monotonic()
        if self.pose_gap_since is None:self.pose_gap_since=now
        clock=self.get_clock().now().nanoseconds/1e9
        if (self.last_valid_scan_stamp is not None and 0<=clock-self.last_valid_scan_stamp<=.3
                and 0<=age<.2 and now-self.pose_gap_since<.2):
            self.waiting_scans+=1;self.pose_gap_waits+=1;self.deskew_status='POSE_GAP_WAIT'
            return True
        return False

    def tick(self):
        if self.input_snapshot is None:
            self.invalid('WAITING_FOR_LIDAR');return
        msg,received=self.pose_ready_snapshot()
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        source_header=Header();source_header.frame_id=self.frame;source_header.stamp=msg.header.stamp
        def invalid(reason):self.invalid(reason,source_header)
        age=self.get_clock().now().nanoseconds/1e9-stamp
        if not msg.header.frame_id or (msg.header.stamp.sec==0 and msg.header.stamp.nanosec==0):
            invalid('INVALID_HEADER');return
        if time.monotonic()-received>self.timeout or abs(age)>self.timeout:
            invalid('STALE_LIDAR');return
        key=(msg.header.frame_id,msg.header.stamp.sec,msg.header.stamp.nanosec)
        if key==self.processed_key:return False  # No work/output; no scan budget spent.
        # Cheap pose coverage preflight precedes XYZ decoding and transforms.
        if self.deskew_enabled:
            try:self.poses.interpolate(stamp+self.scan_time_bounds(msg))
            except ValueError as error:
                if str(error)=='POSE_COVERAGE' and age<self.pose_wait_timeout:
                    self.waiting_scans+=1;self.deskew_status='POSE_COVERAGE';return
                if str(error)=='POSE_GAP' and self.wait_for_pose_gap(age):return
                self.deskew_status=str(error);invalid('DESKEW_'+str(error));return
            except (AssertionError,KeyError,TypeError,IndexError):
                # The normal schema validation below supplies the fault reason.
                pass
        self.last_count=int(msg.width)*int(msg.height)
        if self.last_count>self.cfg.max_input_points:
            self.processed_key=key;invalid('INPUT_OVERLOAD');return
        start=time.monotonic()
        try:
            # Check row/field metadata before interpreting raw bytes.
            if msg.point_step<=0 or msg.row_step<msg.point_step*msg.width or len(msg.data)<msg.row_step*msg.height:
                raise ValueError('PointCloud2 data layout is incomplete')
            names=('x','y','z','time') if self.deskew_enabled else ('x','y','z')
            if self.deskew_enabled and 'time' not in [f.name for f in msg.fields]:
                self.deskew_status='MISSING_POINT_TIME';invalid(self.deskew_status);return
            fields=point_cloud2.read_points(msg,field_names=names,skip_nans=True)
            points=np.column_stack([fields[name].reshape(-1) for name in ('x','y','z')]).astype(float)
            finite=np.isfinite(points).all(axis=1)
            points=points[finite]
            self.stage_ms['decode']=(time.monotonic()-start)*1000.;stage_start=time.monotonic()
            if msg.header.frame_id!=self.frame:
                transform=self.buffer.lookup_transform(self.frame,msg.header.frame_id,Time.from_msg(msg.header.stamp))
                t,q=transform.transform.translation,transform.transform.rotation
                points=apply_transform(points,(t.x,t.y,t.z),(q.x,q.y,q.z,q.w))
            if self.deskew_enabled:
                stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
                offsets=fields['time'].reshape(-1)[finite].astype(float)
                self.point_time_span=float(np.ptp(offsets)) if len(offsets) else 0.
                with self.poses.lock:self.pose_lag=stamp-self.poses.samples[-1][0] if self.poses.samples else None
                try:
                    points=self.poses.deskew(points,offsets,stamp)
                except ValueError as error:
                    self.deskew_status=str(error)
                    # Allow telemetry to cover the end of this scan; do not
                    # mark processed or silently publish uncompensated points.
                    if str(error)=='POSE_GAP' and self.wait_for_pose_gap(age):return
                    if str(error)=='POSE_COVERAGE' and age<self.pose_wait_timeout:
                        self.waiting_scans+=1;return
                    invalid('DESKEW_'+str(error));return
                self.deskew_status='COMPENSATED_HOST_TIME'
                self.compensated_scans+=1
            self.stage_ms['transform_deskew']=(time.monotonic()-stage_start)*1000.;stage_start=time.monotonic()
            result=detect(points,self.cfg)
            self.stage_ms['detection']=(time.monotonic()-stage_start)*1000.
            result.input_count=self.last_count
        except TransformException as error:
            invalid('TF_UNAVAILABLE: '+str(error));return
        except (ValueError,AssertionError,KeyError,TypeError,IndexError) as error:
            self.processed_key=key;invalid('INVALID_CLOUD: '+str(error));return
        self.last_processing_ms=(time.monotonic()-start)*1000.
        self.processed_key=key
        if abs(self.get_clock().now().nanoseconds/1e9-stamp)>self.timeout:
            invalid('STALE_AFTER_PROCESSING');return
        self.last_status=result.status
        self.last_invalid=None if result.valid else result.status
        if result.valid:
            self.last_valid_scan_stamp=stamp;self.pose_gap_since=None
        else:self.last_valid_scan_stamp=None
        header=Header();header.frame_id=self.frame;header.stamp=msg.header.stamp
        publish_start=time.monotonic();self.publish(result,header)
        self.last_publish_ms=(time.monotonic()-publish_start)*1000.

    def publish(self,result,header):
        msg=LidarObstacles();msg.header=header;msg.valid=result.valid;msg.status=result.status
        msg.input_point_count=result.input_count;msg.filtered_point_count=len(result.filtered)
        markers=MarkerArray();clear=Marker();clear.header=header;clear.action=Marker.DELETEALL;markers.markers.append(clear)
        if result.valid:
            for index,item in enumerate(result.objects):
                obj=LidarObstacle();obj.id=index
                obj.center=Point(x=float(item['center'][0]),y=float(item['center'][1]),z=float(item['center'][2]))
                obj.size=Vector3(x=float(item['size'][0]),y=float(item['size'][1]),z=float(item['size'][2]))
                q=obj.orientation;q.x,q.y,q.z,q.w=map(float,item['orientation'])
                obj.support_points=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in item['support_points']]
                obj.low_surface_candidate=item['low_surface_candidate']
                obj.distance_m=item['distance_m'];obj.point_count=item['point_count'];msg.objects.append(obj)
                if self.markers_pub.get_subscription_count()==0:continue
                marker=Marker();marker.header=header;marker.ns='lidar_obstacles';marker.id=2*index
                marker.type = Marker.CUBE
                marker.action = Marker.ADD
                marker.pose.position = obj.center
                marker.pose.orientation = obj.orientation
                marker.scale=Vector3(x=max(.05,obj.size.x),y=max(.05,obj.size.y),z=max(.05,obj.size.z))
                marker.color.r=1.;marker.color.g=.45;marker.color.a=.4
                markers.markers.append(marker)
                label=Marker();label.header=header;label.ns='lidar_obstacles';label.id=2*index+1
                label.type=Marker.TEXT_VIEW_FACING;label.action=Marker.ADD;label.pose.orientation.w=1.
                label.pose.position=Point(x=obj.center.x,y=obj.center.y,z=obj.center.z+obj.size.z/2+.4)
                label.scale.z=.35;label.color.r=label.color.g=label.color.b=label.color.a=1.
                label.text=f'#{index} {obj.distance_m:.1f}m';markers.markers.append(label)
        self.objects_pub.publish(msg);self.markers_pub.publish(markers)
        arrays=((self.filtered_pub,result.filtered),(self.ground_pub,result.ground),
                (self.points_pub,result.obstacle_points if result.valid else np.empty((0,3))))
        for publisher,points in arrays:
            if publisher.get_subscription_count()==0:continue
            cloud=point_cloud2.create_cloud_xyz32(header,np.asarray(points,dtype=np.float32))
            publisher.publish(cloud)

    def diagnostics(self):
        status=DiagnosticStatus(name='lidar_obstacle_detector',hardware_id='MORAI VLP16')
        status.level=DiagnosticStatus.OK if self.last_status=='OK' else DiagnosticStatus.WARN
        if self.last_status.startswith(('STALE','INVALID','TF_')):status.level=DiagnosticStatus.ERROR
        status.message=self.last_status
        values={'scan_age_seconds':self.scan_age(),'input_points':self.last_count,
                'processing_ms':self.last_processing_ms,'publish_ms':self.last_publish_ms,
                'decode_ms':self.stage_ms.get('decode'),'deskew_ms':self.stage_ms.get('transform_deskew'),
                'detection_ms':self.stage_ms.get('detection'),'target_frame':self.frame,
                'deskew':self.deskew_status,'point_time_span_seconds':self.point_time_span,
                'scan_to_latest_pose_seconds':self.pose_lag,'clock_basis':'host_receive_time',
                'compensated_scans':self.compensated_scans,'pose_wait_attempts':self.waiting_scans,
                'pose_ready_selections':self.pose_ready_selections}
        values['deskew_max_pose_gap_s']=self.pose_max_gap
        values['pose_gap_wait_attempts']=self.pose_gap_waits
        with self.poses.lock:
            samples=list(self.poses.samples)
        values['pose_history_samples']=len(samples)
        values['pose_history_max_gap_s']=max((b[0]-a[0] for a,b in zip(samples,samples[1:])),default=None)
        status.values=[KeyValue(key=k,value=str(v)) for k,v in values.items()]
        msg=DiagnosticArray();msg.header.stamp=self.get_clock().now().to_msg();msg.status=[status]
        self.diag_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args,signal_handler_options=SignalHandlerOptions.NO);node=None;executor=None
    stopping=[]
    old_handler=signal.signal(signal.SIGINT,lambda *_:stopping.append(True))
    try:
        node=LidarObstacleDetector();executor=make_single_executor();executor.add_node(node);node.start_processing()
        while rclpy.ok() and not stopping:
            executor.spin_once(timeout_sec=.1)
            if node.processing_error is not None:raise node.processing_error
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        if node is not None:node.stop_processing()
        if executor is not None:executor.shutdown()
        signal.signal(signal.SIGINT,old_handler)
        if node is not None:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
