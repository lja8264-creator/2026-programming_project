"""RouteView migrated to a ROS subscriber: route, vehicle, target and status.

Unlike the standalone demo, map coordinates are not shifted to the first point.
All displays share the explicitly configured MGeo frame.
"""
import csv
import json
import math
import time
from pathlib import Path

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as RosPath
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, RoutePlan
from visualization_msgs.msg import Marker, MarkerArray

from .common import fresh_state, parameter, run


class RouteRviz(Node):
    def __init__(self):
        super().__init__('route_rviz')
        self.frame=parameter(self,'frame_id','mgeo_local')
        recorded=parameter(self,'recorded_route','')
        self.state=None;self.rx=0.;self.route=None;self.target=None;self.target_rx=0.
        self.message='WAIT ROUTE';self.recorded_map=None
        qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.markers=self.create_publisher(MarkerArray,'/morai_demo/markers',qos)
        self.recorded_pub=self.create_publisher(RosPath,'/morai_demo/route',qos)
        self.recorded=RosPath();self.recorded.header.frame_id=self.frame
        if recorded:
            with Path(recorded).open(newline='') as stream:rows=list(csv.DictReader(stream))
            maps=set()
            for row in rows:
                x,y,yaw=float(row['x']),float(row['y']),float(row['yaw']);maps.add(int(row['map_id']))
                if not all(math.isfinite(v) for v in (x,y,yaw)):raise ValueError('Invalid recorded route')
                p=PoseStamped();p.header.frame_id=self.frame;p.pose.position.x=x;p.pose.position.y=y
                p.pose.orientation.z=math.sin(yaw/2);p.pose.orientation.w=math.cos(yaw/2)
                self.recorded.poses.append(p)
            if len(maps)!=1 or len(rows)<2:raise ValueError('Recorded route requires one map and >=2 points')
            self.recorded_map=maps.pop()
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_state,10)
        self.create_subscription(RoutePlan,'/planning/route',self.on_route,qos)
        self.create_subscription(PoseStamped,'/planning/lookahead',self.on_target,10)
        self.create_subscription(String,'/navigation/controller_status',self.on_status,10)
        self.create_timer(.1,self.publish)

    def on_state(self,msg):
        self.state=msg;self.rx=time.monotonic()

    def on_route(self,msg):
        self.route=msg if msg.header.frame_id==self.frame else None
        self.target=None

    def on_target(self,msg):
        if msg.header.frame_id==self.frame:self.target=msg;self.target_rx=time.monotonic()

    def on_status(self,msg):
        try:self.message=json.loads(msg.data)['message']
        except (ValueError,KeyError,TypeError):pass

    def publish(self):
        stamp=self.get_clock().now().to_msg();array=MarkerArray()
        clear=Marker();clear.header.frame_id=self.frame;clear.action=Marker.DELETEALL;array.markers.append(clear)
        def marker(ident,kind,position,color,scale):
            m=Marker();m.header.frame_id=self.frame;m.header.stamp=stamp;m.ns='recorded_route';m.id=ident
            m.type=kind;m.action=Marker.ADD;m.pose.position=position;m.pose.orientation.w=1.
            m.scale.x,m.scale.y,m.scale.z=scale;m.color.r,m.color.g,m.color.b=color;m.color.a=1.
            array.markers.append(m);return m
        if (self.state is not None and self.state.header.frame_id==self.frame
                and (self.state.header.stamp.sec or self.state.header.stamp.nanosec)):
            try:fresh_state(self,self.state,self.rx,self.frame);valid=True
            except ValueError:valid=False
            p=self.state.pose.position
            if all(math.isfinite(v) for v in (p.x,p.y,p.z)):
                m=marker(0,Marker.ARROW,p,(0.,1.,1.) if valid else (1.,0.,0.),(3.,.7,.7))
                m.pose.orientation=self.state.pose.orientation
                label=marker(1,Marker.TEXT_VIEW_FACING,p,(1.,1.,1.),(0.,0.,1.))
                # Message fields are independent copies in the generated ROS types.
                from geometry_msgs.msg import Point
                label.pose.position=Point(x=p.x,y=p.y,z=p.z+3.)
                label.text=self.message+('' if valid else ' [STALE/INVALID]')
        if self.route is not None and self.route.poses:
            marker(2,Marker.SPHERE,self.route.poses[0].pose.position,(0.,1.,0.),(1.,1.,1.))
            marker(3,Marker.SPHERE,self.route.poses[-1].pose.position,(1.,0.,0.),(1.,1.,1.))
            if self.target is not None and time.monotonic()-self.target_rx<.3:
                marker(4,Marker.SPHERE,self.target.pose.position,(1.,1.,0.),(.8,.8,.8))
        self.markers.publish(array)
        # Recorded CSV is visualization-only and hidden on a known map mismatch.
        recorded=self.recorded
        if self.state is not None and self.recorded_map is not None and self.state.map_id!=self.recorded_map:
            recorded=RosPath();recorded.header.frame_id=self.frame
        recorded.header.stamp=stamp;self.recorded_pub.publish(recorded)


def main(args=None):
    run(RouteRviz,args)
