"""Receive the existing labeling camera's signs; publish highway road context."""
import json,math,socket,time
import rclpy
from morai_common.executor import spin as morai_spin
from rclpy.node import Node
from rclpy.qos import QoSProfile,DurabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from morai_common.road_speed import HighwaySignConfirmation,MINIMUM_110_CONFIDENCE,HIGHWAY_CRUISE_KMH
from morai_common.occupancy import stamp_seconds


class RoadSpeedModeNode(Node):
    def __init__(self):
        super().__init__('road_speed_mode')
        self.normal=float(self.declare_parameter('normal_cruise_kmh',60.).value)
        if not 0<self.normal<=60.:raise ValueError('Invalid normal cruise')
        port=int(self.declare_parameter('sign_port',9211).value)
        if not 1024<=port<=65535 or port in (9093,9094,7505,7605):raise ValueError('Invalid sign input port')
        self.sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.sock.bind(('127.0.0.1',port));self.sock.setblocking(False)
        self.sign=HighwaySignConfirmation();self.state=None;self.state_rx=0.;self.previous=None
        self.toll_entries=self._load_toll_entries(str(self.declare_parameter('map_links_file','').value))
        self.pub=self.create_publisher(String,'/behavior/road_speed_mode',QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.detections=self.create_publisher(String,'/perception/speed_sign_detections',1)
        self.create_subscription(CmdAndPoseVel,'/vehicle/state',self.on_state,1)
        self.create_service(Trigger,'/behavior/reset_road_speed',self.reset)
        self.create_timer(.02,self.receive);self.create_timer(.1,self.tick)

    def _load_toll_entries(self,path):
        """Entry point and heading of every mapped toll_gate link with no toll_gate predecessor."""
        if not path:
            try:
                from ament_index_python.packages import get_package_share_directory
                path=get_package_share_directory('morai_navigation')+'/maps/katri/link_set.json'
            except Exception:return []
        try:rows=json.load(open(path))
        except (OSError,ValueError):
            self.get_logger().warning(f'Toll gate release disabled: cannot read {path}');return []
        tolls=[r for r in rows if r.get('road_type')=='toll_gate' and len(r.get('points') or [])>=2]
        ends={tuple(round(v,1) for v in r['points'][-1][:2]) for r in tolls}
        entries=[]
        for r in tolls:
            a,b=r['points'][0][:2],r['points'][1][:2]
            if tuple(round(v,1) for v in a) in ends:continue  # second booth segment
            entries.append((float(a[0]),float(a[1]),math.atan2(b[1]-a[1],b[0]-a[0])))
        self.get_logger().info(f'Toll gate highway release armed at {len(entries)} entries')
        return entries

    def _near_toll(self,msg):
        """Heading the same way as a toll lane, within 130 m before its entry or inside the plaza."""
        p=msg.pose.position;q=msg.pose.orientation
        yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
        for x,y,h in self.toll_entries:
            if abs((yaw-h+math.pi)%(2*math.pi)-math.pi)>math.radians(30):continue
            dx,dy=x-p.x,y-p.y;ahead=dx*math.cos(h)+dy*math.sin(h);lateral=-dx*math.sin(h)+dy*math.cos(h)
            if -45.<=ahead<=130. and abs(lateral)<=8.:return True
        return False

    def reset(self,request,response):
        self.sign.reset();response.success=True;response.message='NORMAL road speed restored';return response

    def on_state(self,msg):
        now=self.get_clock().now().nanoseconds/1e9;stamp=stamp_seconds(msg.header.stamp)
        if msg.status!=msg.VALID or not 0<=now-stamp<=.3:return
        if self.previous is not None:
            old=self.previous;dt=stamp-stamp_seconds(old.header.stamp)
            distance=math.hypot(msg.pose.position.x-old.pose.position.x,msg.pose.position.y-old.pose.position.y)
            if (msg.map_id!=old.map_id or msg.header.frame_id!=old.header.frame_id
                    or dt<0 or 0<dt<=1. and distance>max(5.,max(abs(old.twist.linear.x),abs(msg.twist.linear.x))*dt+2.)):
                self.sign.reset();self.sign.last_image=stamp
        if self.sign.highway and self.toll_entries and self._near_toll(msg):
            # Toll plaza (map limit 60 km/h) ends the highway section: normal cruise from here on.
            self.sign.reset();self.sign.last_image=stamp
            self.get_logger().info('Toll gate ahead: highway mode released, normal cruise')
        self.state=msg;self.previous=msg;self.state_rx=time.monotonic()

    def receive(self):
        for _ in range(32):
            try:data,peer=self.sock.recvfrom(65536)
            except BlockingIOError:break
            if peer[0]!='127.0.0.1':continue
            now=self.get_clock().now().nanoseconds/1e9
            if self.state is None or time.monotonic()-self.state_rx>.3:continue
            try:
                event=json.loads(data)
                if self.sign.observe(event,now):self.get_logger().info('Confirmed speed_110: highway cruise 100 km/h, following gap 23 m')
                self.detections.publish(String(data=json.dumps(event,allow_nan=False)))
            except (ValueError,TypeError,UnicodeError):continue

    def tick(self):
        now=self.get_clock().now().nanoseconds/1e9;s=self.state
        valid=bool(s is not None and time.monotonic()-self.state_rx<=.3 and 0<=now-stamp_seconds(s.header.stamp)<=.3)
        self.pub.publish(String(data=json.dumps(dict(stamp_s=now,input_valid=valid,
            minimum_sign_confidence=MINIMUM_110_CONFIDENCE,
            state_stamp_s=stamp_seconds(s.header.stamp)if s is not None else 0.,
            frame_id=s.header.frame_id if s is not None else '',map_id=s.map_id if s is not None else -1,
            mode='HIGHWAY'if self.sign.highway else 'NORMAL',cruise_kmh=HIGHWAY_CRUISE_KMH if self.sign.highway else self.normal,
            merge_follow_gap_m=23. if self.sign.highway else 3.,confirmed_image_stamp_s=self.sign.confirmed_at),allow_nan=False)))

    def destroy_node(self):
        self.sock.close();return super().destroy_node()


def main(args=None):
    rclpy.init(args=args);node=None
    try:node=RoadSpeedModeNode();morai_spin(node)
    except KeyboardInterrupt:pass
    finally:
        if node:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
