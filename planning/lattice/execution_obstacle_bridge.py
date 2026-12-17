"""Fresh scan-time safety occupancy, independent of slow route calculations.

Sensor timestamps are preserved. No path selection or vehicle command publisher.
The planner and this bridge use the same decoder and occupancy serialization.
"""
from morai_common.obstacle_age import age_stop_enabled

import time,json
from rclpy.node import Node
from rclpy.qos import QoSProfile,ReliabilityPolicy
from nav_msgs.msg import Odometry
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacles,TrackedObstacles
from tf2_ros import TransformException
from std_msgs.msg import String
from morai_common.occupancy import stamp_seconds
from .common import parameter,fresh_state,run
from .lattice_inspector import LatticeInspector
from .scan_obstacle_buffer import ScanObstacleBuffer
from .planning_occupancy import occupancy_message,inherit_source_metadata


class ExecutionObstacleBridge(Node):
    obstacle_snapshot=LatticeInspector.obstacle_snapshot

    def __init__(self):
        super().__init__('execution_obstacle_bridge')
        self.obstacle_age_stop_enabled=parameter(self,'obstacle_age_stop_enabled',True)
        self.frame=parameter(self,'frame_id','mgeo_local');self.obstacle_timeout=parameter(self,'obstacle_timeout',.5)
        self.immediate_updates=parameter(self,'immediate_scan_updates',False)
        self.raw_pending=False;self.raw_arrived=None
        self.state=None;self.state_rx=0.;self.raw=None;self.raw_rx=0.;self.objects=None;self.objects_rx=0.
        self.effective_obstacle_stamp=None;self.scan_buffer=ScanObstacleBuffer(self.frame,cache_geometry=True);self.last_key=None
        self.cached_source=None;self.cached_input=None;self.cached_map=None;self.cached_at=None
        self.pub=self.create_publisher(TrackedObstacles,'/safety/current_obstacles',1)
        self.timing_pub=self.create_publisher(String,'/safety/occupancy_timing',1)
        latest=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_state,1)
        self.create_subscription(Odometry,'/localization/kinematic_state',self.on_pose,256)
        self.create_subscription(LidarObstacles,'/perception/lidar_obstacles',self.on_raw,latest)
        self.create_subscription(TrackedObstacles,'/perception/planning_obstacles',self.on_obstacles,latest)
        self.create_timer(.04,self.tick)

    def on_raw(self,msg):
        source_stamp=stamp_seconds(msg.header.stamp)
        if self.raw is not None and source_stamp>0 and source_stamp<stamp_seconds(self.raw.header.stamp):return
        LatticeInspector.on_raw(self,msg)
        if self.raw is not msg:return
        self.raw_arrived=time.monotonic()
        self.raw_pending=bool(msg.valid and msg.header.frame_id==self.scan_buffer.base and source_stamp>0)
        if self.immediate_updates:self.tick()

    def on_obstacles(self,msg):
        previous=self.objects;LatticeInspector.on_obstacles(self,msg)
        if self.immediate_updates and self.objects is not previous:self.tick()

    def on_pose(self,msg):
        self.scan_buffer.add_pose(msg)
        if self.immediate_updates and self.raw_pending:self.tick()

    def on_state(self,msg):
        if self.state is not None and msg.map_id!=self.state.map_id:
            self.raw=None;self.objects=None;self.scan_buffer.clear();self.last_key=None
            self.cached_input=None;self.raw_pending=False
        self.state=msg;self.state_rx=time.monotonic()

    def unchanged_fresh_input(self,now):
        """Skip repeat hull construction, never the input-validity watchdog.

        Messages are callback-owned immutable snapshots. With expiry enabled,
        source and receive times must both remain fresh. The MORAI opt-out may
        retain the same observation; its timestamp is never renewed.
        """
        if (self.last_key is None or self.cached_input is None or self.cached_map!=self.state.map_id
                or self.cached_at is None or now<self.cached_at):return False
        received=time.monotonic()
        if self.cached_source=='FRESH_SCAN_OCCUPANCY':
            msg=self.raw
            if msg is not self.cached_input or not msg.valid or msg.header.frame_id!=self.scan_buffer.base:return False
            stamp=stamp_seconds(msg.header.stamp)
            return ((not age_stop_enabled(self) or (0<=received-self.raw_rx<=self.obstacle_timeout and 0<=now-stamp<=self.obstacle_timeout))
                    and self.scan_buffer.last is not None and self.scan_buffer.last>=stamp)
        if self.cached_source=='TRACKED_OCCUPANCY':
            msg=self.objects
            if (msg is not self.cached_input or not msg.valid or msg.header.frame_id!=self.frame
                    or msg.map_id!=self.state.map_id):return False
            # A fresh raw input may become transformable when odometry arrives.
            # Keep retrying it rather than pinning the canonical fallback.
            raw=self.raw
            if (raw is not None and raw.valid and 0<=received-self.raw_rx<=self.obstacle_timeout
                    and 0<=now-stamp_seconds(raw.header.stamp)<=self.obstacle_timeout):return False
            if (raw is not None and not raw.valid and 0<=received-self.raw_rx<=self.obstacle_timeout
                    and stamp_seconds(raw.header.stamp)>=stamp_seconds(msg.header.stamp)):return False
            return (not age_stop_enabled(self) or (0<=received-self.objects_rx<=self.obstacle_timeout
                    and 0<=now-stamp_seconds(msg.header.stamp)<=self.obstacle_timeout))
        return False

    def tick(self):
        started=time.monotonic()
        stamp=self.get_clock().now().to_msg();now=stamp_seconds(stamp)
        try:
            fresh_state(self,self.state,self.state_rx,self.frame)
            if self.unchanged_fresh_input(now):return
            objects,source,_=self.obstacle_snapshot(now)
            if source=='TRACKED_OCCUPANCY':
                if self.objects is None or self.effective_obstacle_stamp!=self.objects.header.stamp:
                    raise ValueError('Canonical metadata source stamp mismatch')
                objects=inherit_source_metadata(objects,self.objects)
            key=(self.effective_obstacle_stamp.sec,self.effective_obstacle_stamp.nanosec,source,self.state.map_id)
            self.cached_source=source;self.cached_input=self.raw if source=='FRESH_SCAN_OCCUPANCY' else self.objects
            self.cached_map=self.state.map_id;self.cached_at=now
            if key==self.last_key:return
            z=self.state.pose.position.z
            objects=[o for o in objects if o['center'][2]-o['size'][2]/2<=z+2.1 and o['center'][2]+o['size'][2]/2>=z+.1]
            msg=occupancy_message(objects,self.effective_obstacle_stamp,self.frame,self.state.map_id,now)
            self.pub.publish(msg);self.last_key=key
            if source=='FRESH_SCAN_OCCUPANCY':self.raw_pending=False
            done=self.get_clock().now().nanoseconds/1e9
            self.timing_pub.publish(String(data=json.dumps(dict(source=source,
                source_stamp_s=stamp_seconds(self.effective_obstacle_stamp),published_at_s=done,
                source_age_s=done-stamp_seconds(self.effective_obstacle_stamp),
                bridge_processing_ms=(time.monotonic()-started)*1000.,
                raw_callback_to_publish_ms=(time.monotonic()-self.raw_arrived)*1000.
                    if source=='FRESH_SCAN_OCCUPANCY' and self.raw_arrived is not None else None,
                object_count=len(objects),immediate_updates=self.immediate_updates),allow_nan=False)))
        except (ValueError,TransformException) as error:
            self.last_key=None;self.cached_input=None;msg=TrackedObstacles();msg.header.frame_id=self.frame;msg.header.stamp=stamp
            msg.map_id=self.state.map_id if self.state else -1;msg.status=str(error);self.pub.publish(msg)


def main(args=None):run(ExecutionObstacleBridge,args)
