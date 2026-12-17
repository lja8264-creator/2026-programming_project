"""MGeo boundaries and road nodes, preserving original local coordinates."""
import json
import math
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Point
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from visualization_msgs.msg import Marker, MarkerArray

from .common import parameter, run
from .road_geometry import road_ribbon


class MapPublisher(Node):
    def __init__(self):
        super().__init__('mgeo_map_publisher')
        default = str(Path(get_package_share_directory('morai_navigation'))/'maps/katri')
        folder = Path(parameter(self, 'map_path', default))
        frame = parameter(self, 'frame_id', 'mgeo_local')
        boundaries = json.loads((folder/'lane_boundary_set.json').read_text())
        nodes = json.loads((folder/'node_set.json').read_text())
        links = json.loads((folder/'link_set.json').read_text())
        parking_file=folder/'parking_space_set.json'
        parking_spaces=json.loads(parking_file.read_text()) if parking_file.exists() else []
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(MarkerArray, '/mgeo/lane_boundaries', qos)
        self.nodes_publisher = self.create_publisher(MarkerArray, '/mgeo/road_nodes', qos)
        self.surface_pub = self.create_publisher(MarkerArray, '/mgeo/road_surface', qos)
        self.centerlines_pub = self.create_publisher(MarkerArray, '/mgeo/road_centerlines', qos)
        self.parking_pub = self.create_publisher(MarkerArray, '/mgeo/parking_spaces', qos)
        self.paint_pub = self.create_publisher(MarkerArray, '/parking/paint_map', qos)
        paint_config=Path(__file__).resolve().parents[3]/'config'
        paint_default=str(paint_config/('topdown_parking_lines.json' if (paint_config/'topdown_parking_lines.json').exists() else 'observed_parking_lines.json')) if folder.name=='katri' else ''
        self.paint_path=Path(parameter(self,'observed_parking_lines_path',paint_default)) if paint_default else None
        self.paint_mtime=None;self.paint_array=MarkerArray()
        self.parking_heights=[(sum(p[0] for p in r['points'])/len(r['points']),sum(p[1] for p in r['points'])/len(r['points']),sum(p[2] for p in r['points'])/len(r['points'])) for r in parking_spaces]
        self.frame=frame
        self.parking_array = MarkerArray()
        self.surface_array, self.centerlines_array = MarkerArray(), MarkerArray()
        self.static_published = False
        self.array, self.nodes_array = MarkerArray(), MarkerArray()
        for index, row in enumerate(boundaries):
            points = row.get('points', [])
            if len(points)<2:
                continue
            if not all(len(p)==3 and all(math.isfinite(float(v)) for v in p) for p in points):
                raise ValueError('Invalid boundary: '+str(row['idx']))
            m=Marker();m.header.frame_id=frame;m.ns='lane_boundaries';m.id=index
            m.type=Marker.LINE_STRIP;m.action=Marker.ADD;m.pose.orientation.w=1.;m.scale.x=.18
            colors=row.get('lane_color') or ['white']
            m.color.r=m.color.g=m.color.a=1.;m.color.b=0. if colors[0]=='yellow' else 1.
            m.points=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in points]
            self.array.markers.append(m)
        m=Marker();m.header.frame_id=frame;m.ns='road_nodes';m.id=0;m.type=Marker.POINTS
        m.pose.orientation.w=1.;m.scale.x=m.scale.y=1.;m.color.g=m.color.b=m.color.a=1.
        for row in nodes:
            x,y,z=map(float,row['point'])
            if not all(math.isfinite(v) for v in (x,y,z)):
                raise ValueError('Invalid road node')
            m.points.append(Point(x=x,y=y,z=z+.1))
        self.nodes_array.markers.append(m)
        for row in links:
            if row.get('lazy_init') or len(row.get('points',[]))<2:continue
            center=Marker();center.header.frame_id=frame;center.ns='road_centerlines';center.id=len(self.centerlines_array.markers)
            center.type=Marker.LINE_STRIP;center.pose.orientation.w=1.;center.scale.x=.06
            center.color.b=center.color.g=1.;center.color.a=.6
            center.points=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in row['points']]
            self.centerlines_array.markers.append(center)
            width_start=float(row.get('width_start') or 3.5);width_end=float(row.get('width_end') or width_start)
            triangles=road_ribbon(row['points'],width_start,width_end)
            surface=Marker();surface.header.frame_id=frame;surface.ns='road_surface_display';surface.id=len(self.surface_array.markers)
            surface.type=Marker.TRIANGLE_LIST;surface.pose.orientation.w=1.
            surface.scale.x=surface.scale.y=surface.scale.z=1.
            surface.color.r=.17;surface.color.g=.19;surface.color.b=.22;surface.color.a=1.
            surface.points=[Point(x=float(x),y=float(y),z=float(z)) for x,y,z in triangles]
            self.surface_array.markers.append(surface)
        for index,row in enumerate(parking_spaces):
            points=row.get('points',[])
            if len(points)<3 or not all(len(p)==3 and all(math.isfinite(float(v)) for v in p) for p in points):
                raise ValueError('Invalid parking space: '+str(row.get('idx')))
            if points[0]!=points[-1]:points=points+[points[0]]
            marker=Marker();marker.header.frame_id=frame;marker.ns='mapped_parking_spaces';marker.id=index
            marker.type=Marker.LINE_STRIP;marker.pose.orientation.w=1.;marker.scale.x=.12
            marker.color.r=.15;marker.color.g=.9;marker.color.b=1.;marker.color.a=1.
            marker.points=[Point(x=float(x),y=float(y),z=float(z)+.08) for x,y,z in points]
            self.parking_array.markers.append(marker)
        self.publish()
        self.create_timer(3., self.publish)
        self.get_logger().info(f'MGeo: {len(self.array.markers)} boundaries, {len(nodes)} road nodes, {len(self.parking_array.markers)} parking areas')

    def refresh_paint_map(self):
        if self.paint_path is None or not self.paint_path.is_file():return
        modified=self.paint_path.stat().st_mtime_ns
        if modified==self.paint_mtime:return
        try:
            data=json.loads(self.paint_path.read_text())
            if data.get('schema_version')!=1 or data.get('frame_id')!=self.frame or data.get('map_id')!=1:
                raise ValueError('Observed paint map frame/schema mismatch')
            groups={}
            for line in data['lines']:
                kind=line.get('kind','parking_paint')
                if kind not in groups:
                    marker=Marker();marker.header.frame_id=self.frame;marker.ns='static_parking_layout_'+kind;marker.id=len(groups)
                    marker.type=Marker.LINE_LIST;marker.action=Marker.ADD;marker.pose.orientation.w=1.;marker.scale.x=.09
                    marker.color.r=marker.color.g=marker.color.b=marker.color.a=1.
                    if kind=='access_hatching':marker.color.g=.75;marker.color.b=.25
                    groups[kind]=marker
                marker=groups[kind]
                points=line['points']
                if len(points)!=2 or not all(len(p)==2 and all(math.isfinite(float(v)) for v in p) for p in points):
                    raise ValueError('Invalid observed paint line')
                if math.dist(points[0],points[1])>25.:raise ValueError('Observed paint line too long')
                cx=sum(p[0] for p in points)/2;cy=sum(p[1] for p in points)/2
                z=min(self.parking_heights,key=lambda p:(p[0]-cx)**2+(p[1]-cy)**2)[2]+.12 if self.parking_heights else .1
                marker.points.extend(Point(x=float(x),y=float(y),z=float(z)) for x,y in points)
            special_markers=[]
            for index,space in enumerate(data.get('special_spaces',[])):
                polygon=space['polygon'];kind=space['kind']
                if kind not in ('accessible','pregnancy') or len(polygon)!=4 or not all(len(p)==2 and all(math.isfinite(float(v)) for v in p) for p in polygon):
                    raise ValueError('Invalid special parking region')
                cx=sum(p[0] for p in polygon)/4;cy=sum(p[1] for p in polygon)/4
                z=min(self.parking_heights,key=lambda p:(p[0]-cx)**2+(p[1]-cy)**2)[2]+.13 if self.parking_heights else .11
                rgb=(.15,.5,1.) if kind=='accessible' else (1.,.3,.65)
                fill=Marker();fill.header.frame_id=self.frame;fill.ns='special_parking_fill';fill.id=index
                fill.type=Marker.TRIANGLE_LIST;fill.pose.orientation.w=1.;fill.scale.x=fill.scale.y=fill.scale.z=1.
                fill.color.r,fill.color.g,fill.color.b=rgb;fill.color.a=.3
                fill.points=[Point(x=float(polygon[i][0]),y=float(polygon[i][1]),z=z) for i in (0,1,2,0,2,3)]
                edge=Marker();edge.header.frame_id=self.frame;edge.ns='special_parking_outline';edge.id=index
                edge.type=Marker.LINE_STRIP;edge.pose.orientation.w=1.;edge.scale.x=.13
                edge.color.r,edge.color.g,edge.color.b=rgb;edge.color.a=1.
                edge.points=[Point(x=float(x),y=float(y),z=z+.01) for x,y in polygon+[polygon[0]]]
                special_markers.extend((fill,edge))
            self.paint_array=MarkerArray(markers=list(groups.values())+special_markers);self.paint_mtime=modified
            count=sum(len(m.points)//2 for m in groups.values())
            self.get_logger().info(f'Static parking layout: {count} line segments from {data.get("source","recording")}')
        except (ValueError,KeyError,TypeError,OSError) as error:
            self.get_logger().warning('Cannot load observed parking paint: '+str(error))

    def publish(self):
        self.refresh_paint_map()
        stamp=self.get_clock().now().to_msg()
        for m in self.array.markers+self.nodes_array.markers:m.header.stamp=stamp
        self.publisher.publish(self.array)
        self.nodes_publisher.publish(self.nodes_array)
        if self.paint_array.markers:
            for marker in self.paint_array.markers:marker.header.stamp=stamp
            self.paint_pub.publish(self.paint_array)
        if not self.static_published:
            for m in self.surface_array.markers+self.centerlines_array.markers+self.parking_array.markers:m.header.stamp=stamp
            self.surface_pub.publish(self.surface_array)
            self.centerlines_pub.publish(self.centerlines_array)
            self.parking_pub.publish(self.parking_array)
            self.static_published=True


def main(args=None):
    run(MapPublisher,args)
