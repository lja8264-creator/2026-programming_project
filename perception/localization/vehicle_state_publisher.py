"""Receive MORAI Ego Vehicle Status UDP and publish ROS 2 vehicle state."""

import math
import socket
import struct
import time

import rclpy
from morai_common.executor import spin as morai_spin
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from tf2_ros import TransformBroadcaster
from vehicle_state_interface_msgs.msg import CmdAndPoseVel
from std_msgs.msg import String
import json
from morai_common.udp_timing import enable_kernel_timing,kernel_metadata,sensor_timestamp_ns


def parse_status(packet):
    """Decode the 181/245-byte layouts used by this MORAI installation.

    Position is simulator-local metres, Euler angles degrees, and speed km/h.
    The raw simulator timestamp is used only to reject duplicate samples.
    """
    if len(packet) not in (181, 245):
        return None
    if packet[:11] != b'#MoraiInfo$' or packet[-2:] != b'\r\n':
        return None
    if struct.unpack_from('<I', packet, 11)[0] != len(packet) - 29:
        return None
    speed = struct.unpack_from('<f', packet, 37)[0] / 3.6
    pose = struct.unpack_from('<6f', packet, 77)
    if not all(math.isfinite(value) for value in (*pose, speed)):
        return None
    auxiliary=None
    dimensions=struct.unpack_from('<6f',packet,53)
    if (packet[36] in (1,2,3,4,5) and all(math.isfinite(v) and 0<v<20 for v in dimensions)
            and 1<dimensions[4]<8 and abs(dimensions[0]-sum(dimensions[3:]))<.3):
        auxiliary=dict(gear=int(packet[36]),length_m=dimensions[0],width_m=dimensions[1],height_m=dimensions[2],
                       front_overhang_m=dimensions[3],wheelbase_m=dimensions[4],rear_overhang_m=dimensions[5])
        # MORAI 26.R1 Ego Vehicle Status: front/rear steer at offsets 137/141,
        # degrees. Keep raw simulator sign; do not invent a left-positive mapping.
        # Official layout: https://help-morai-sim.scrollhelp.site/ko/morai-sim-drive/26.R1/udp-1
        # Legacy 181-byte layouts are deliberately not assigned this extension.
        if len(packet)==245:
            front_steer,rear_steer=struct.unpack_from('<2f',packet,137)
            if all(math.isfinite(v) and abs(v)<=90. for v in (front_steer,rear_steer)):
                auxiliary.update(front_steer_angle_deg_raw=front_steer,
                                 rear_steer_angle_deg_raw=rear_steer,
                                 steering_sign_validated=False)
    return {
        'timestamp': packet[27:35],
        'map_id': struct.unpack_from('<i', packet, 41)[0],
        'pose': pose,
        'speed': speed,
        'packet_length': len(packet),
        'parking_telemetry':auxiliary,
    }


def transform_state(pose, offset, yaw_offset):
    """Apply a rigid yaw/translation transform and return position/quaternion."""
    x, y, z, roll, pitch, heading = pose
    angle = math.radians(yaw_offset)
    c, s = math.cos(angle), math.sin(angle)
    position = (c*x - s*y + offset[0], s*x + c*y + offset[1], z + offset[2])
    roll, pitch, yaw = map(math.radians, (roll, pitch, heading + yaw_offset))
    cr, sr = math.cos(roll/2), math.sin(roll/2)
    cp, sp = math.cos(pitch/2), math.sin(pitch/2)
    cy, sy = math.cos(yaw/2), math.sin(yaw/2)
    quaternion = (sr*cp*cy - cr*sp*sy, cr*sp*cy + sr*cp*sy,
                  cr*cp*sy - sr*sp*cy, cr*cp*cy + sr*sp*sy)
    return position, quaternion


class VehicleStatePublisher(Node):
    """Publish received state only; report missing/stale input separately."""

    def __init__(self):
        super().__init__('vehicle_state_publisher')
        defaults = {
            'bind_ip': '0.0.0.0', 'status_port': 9094,
            'frame_id': 'morai_local', 'child_frame_id': 'base_link',
            'offset_x': 0.0, 'offset_y': 0.0, 'offset_z': 0.0,
            'yaw_offset_deg': 0.0, 'stale_timeout': 0.3, 'publish_tf': False,
            'receive_period_s': 0.02,
            # 'truth' = MORAI ego-status pose (default); 'gnss' = /localization/gnss_kinematic_state
            'pose_source': 'truth', 'gnss_max_age_s': 0.15,
        }
        self.config = {
            key: self.declare_parameter(
                key, value, ParameterDescriptor(read_only=True)).value
            for key, value in defaults.items()
        }
        cfg = self.config
        if self.get_parameter('use_sim_time').value:
            raise ValueError('Kernel receipt timestamps require host ROS time')
        if not 1 <= cfg['status_port'] <= 65535:
            raise ValueError('status_port must be between 1 and 65535')
        for key in ('offset_x', 'offset_y', 'offset_z', 'yaw_offset_deg', 'stale_timeout'):
            if not math.isfinite(cfg[key]):
                raise ValueError(key + ' must be finite')
        if not math.isfinite(cfg['receive_period_s']) or not .001<=cfg['receive_period_s']<=.1:
            raise ValueError('receive_period_s must be between 0.001 and 0.1 seconds')
        if cfg['stale_timeout'] <= 0:
            raise ValueError('stale_timeout must be positive')
        if not cfg['frame_id'] or not cfg['child_frame_id'] or cfg['frame_id'] == cfg['child_frame_id']:
            raise ValueError('Frame names must be nonempty and distinct')
        if cfg['pose_source'] not in ('truth', 'gnss'):
            raise ValueError("pose_source must be 'truth' or 'gnss'")
        self.gnss_pose = None; self.gnss_rx = None; self.pose_fault = None; self.gnss_rejected = 0
        if cfg['pose_source'] == 'gnss':
            from rclpy.qos import qos_profile_sensor_data
            self.create_subscription(Odometry, '/localization/gnss_kinematic_state', self.on_gnss, qos_profile_sensor_data)
        self.publisher = self.create_publisher(Odometry, '/localization/kinematic_state', 256)
        self.source_publisher=self.create_publisher(Odometry,'/localization/source_kinematic_state',50)
        # Diagnostic only (nothing subscribes for control): MORAI ground-truth pose for GNSS comparison.
        self.truth_debug_publisher=self.create_publisher(Odometry,'/debug/morai_truth_pose',10)
        # Wheel-speed only (no pose): CAN-equivalent input for the GNSS/IMU localizer.
        self.wheel_publisher=self.create_publisher(Odometry,'/vehicle/wheel_odometry',50)
        self.diagnostics = self.create_publisher(DiagnosticArray, '/vehicle/status', 10)
        self.tf = TransformBroadcaster(self) if cfg['publish_tf'] else None
        self.state_publisher = self.create_publisher(CmdAndPoseVel, '/vehicle/state', 10)
        self.parking_telemetry_publisher=self.create_publisher(String,'/vehicle/parking_telemetry',1)
        self.last_odometry = None
        self.packet_length = 0
        self.last_rx = None
        self.last_timestamp = None
        self.map_id = None
        self.fault = None
        self.received = 0
        self.udp_packets=0;self.duplicate_packets=0
        self.odom_published=0;self.metadata_errors=0;self.kernel_drops=0
        self.invalid = 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            enable_kernel_timing(self.sock)
            self.sock.bind((cfg['bind_ip'], cfg['status_port']))
        except OSError as error:
            self.sock.close()
            raise RuntimeError(
                f"Cannot bind UDP {cfg['bind_ip']}:{cfg['status_port']}: {error}. "
                'Close any other MORAI status receiver using this port.') from error
        self.sock.setblocking(False)
        self.create_timer(cfg['receive_period_s'], self.receive)
        self.create_timer(0.1, self.publish_diagnostics)
        self.get_logger().info(
            f"Listening on UDP {cfg['bind_ip']}:{cfg['status_port']}; "
            f"frame={cfg['frame_id']}; no vehicle commands are sent.")

    def receive(self):
        """Preserve real pose history; deliver only the newest control state."""
        observations=[]
        for _ in range(100):
            try:
                packet, ancillary, flags, _ = self.sock.recvmsg(4096,socket.CMSG_SPACE(16)+socket.CMSG_SPACE(4))
            except BlockingIOError:
                break
            self.udp_packets+=1
            if flags&(socket.MSG_TRUNC|socket.MSG_CTRUNC):
                self.metadata_errors+=1;continue
            try:stamp_ns,drops=kernel_metadata(ancillary)
            except ValueError:
                self.metadata_errors+=1;continue
            if drops is not None:self.kernel_drops=drops
            age=(self.get_clock().now().nanoseconds-stamp_ns)/1e9
            if age<0:self.metadata_errors+=1;continue
            data = parse_status(packet)
            if data is None:
                self.invalid += 1
                continue
            if self.map_id is None:
                self.map_id = data['map_id']
            if data['map_id'] != self.map_id:
                if self.fault is None:
                    self.fault = 'Map changed; verify coordinate alignment and restart node'
                    self.get_logger().error(self.fault)
                observations.clear()
            if self.fault is not None:continue
            if data['timestamp'] == self.last_timestamp:
                self.duplicate_packets+=1;continue
            self.last_timestamp = data['timestamp']
            self.last_rx = time.monotonic()-age
            self.received += 1
            observations.append((data,stamp_ns))
        if not observations or self.fault is not None:
            return
        for data,stamp_ns in observations:self.publish_odometry(data,stamp_ns)
        # Command consumers receive the newest observation once per drain.
        age=time.monotonic()-self.last_rx
        if self.pose_fault:
            self.publish_vehicle_state(CmdAndPoseVel.STALE,self.pose_fault);return
        condition=CmdAndPoseVel.STALE if age>self.config['stale_timeout'] else CmdAndPoseVel.VALID
        self.publish_vehicle_state(condition,'STALE: vehicle status lost' if condition==CmdAndPoseVel.STALE else 'RECEIVING')

    def on_gnss(self, msg):
        self.gnss_pose = msg; self.gnss_rx = time.monotonic()

    def gnss_pose_now(self, truth_z, speed):
        """GNSS/IMU pose propagated to now; None (fail closed) when missing or old."""
        if self.gnss_pose is None or self.gnss_rx is None:
            return None, 'GNSS_POSE_WAITING'
        age = time.monotonic() - self.gnss_rx
        if not 0 <= age <= self.config['gnss_max_age_s']:
            return None, f'GNSS_POSE_STALE {age:.2f}s'
        p = self.gnss_pose.pose.pose.position; o = self.gnss_pose.pose.pose.orientation
        yaw = math.atan2(2*(o.w*o.z+o.x*o.y), 1-2*(o.y*o.y+o.z*o.z))
        # MORAI GPS gives no altitude (RMC only): keep the vehicle-status z for 3-D sensor frames.
        position = (p.x + speed*math.cos(yaw)*age, p.y + speed*math.sin(yaw)*age, truth_z)
        return (position, (o.x, o.y, o.z, o.w)), None

    def publish_odometry(self,latest,stamp_ns):
        cfg = self.config
        position, quaternion = transform_state(
            latest['pose'], [cfg['offset_x'], cfg['offset_y'], cfg['offset_z']],
            cfg['yaw_offset_deg'])
        wheel = Odometry()
        wheel.header.stamp.sec, wheel.header.stamp.nanosec = divmod(stamp_ns, 10**9)
        wheel.header.frame_id = cfg['child_frame_id']; wheel.child_frame_id = cfg['child_frame_id']
        wheel.twist.twist.linear.x = latest['speed']
        self.wheel_publisher.publish(wheel)
        if cfg['pose_source'] == 'gnss':
            truth = Odometry(); truth.header.stamp.sec, truth.header.stamp.nanosec = divmod(stamp_ns, 10**9)
            truth.header.frame_id = cfg['frame_id']; truth.child_frame_id = cfg['child_frame_id']
            truth.pose.pose.position.x, truth.pose.pose.position.y, truth.pose.pose.position.z = position
            tq = truth.pose.pose.orientation; tq.x, tq.y, tq.z, tq.w = quaternion
            truth.twist.twist.linear.x = latest['speed']
            self.truth_debug_publisher.publish(truth)
            pose, fault = self.gnss_pose_now(position[2], latest['speed'])
            self.pose_fault = fault
            if pose is None:
                self.gnss_rejected += 1
                return
            position, quaternion = pose
        msg = Odometry()
        # Original kernel host receipt, shared with the LiDAR time basis.
        # A delayed drain must not mint a fresh timestamp or erase real poses.
        msg.header.stamp.sec,msg.header.stamp.nanosec=divmod(stamp_ns,10**9)
        msg.header.frame_id = cfg['frame_id']
        msg.child_frame_id = cfg['child_frame_id']
        msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = position
        q = msg.pose.pose.orientation
        q.x, q.y, q.z, q.w = quaternion
        msg.twist.twist.linear.x = latest['speed']
        self.last_odometry = msg
        if latest.get('parking_telemetry') is not None:
            telemetry=dict(latest['parking_telemetry'],receipt_ns=stamp_ns,stamp_sec=stamp_ns/1e9,map_id=latest['map_id'],
                frame_id=cfg['frame_id'],packet_length=latest['packet_length'])
            self.parking_telemetry_publisher.publish(String(data=json.dumps(telemetry,allow_nan=False)))
        self.packet_length = latest['packet_length']
        self.publisher.publish(msg)
        # Keep the existing receipt-time topic for existing control consumers.
        # Perception can align camera and odometry using the native source clock.
        try:
            source_ns=sensor_timestamp_ns(latest['timestamp'])
            if -.02<=(stamp_ns-source_ns)/1e9<=.5:
                import copy
                source=copy.deepcopy(msg)
                source.header.stamp.sec,source.header.stamp.nanosec=divmod(source_ns,10**9)
                self.source_publisher.publish(source)
        except ValueError:pass
        self.odom_published+=1
        if self.tf is not None:
            transform = TransformStamped()
            transform.header = msg.header
            transform.child_frame_id = msg.child_frame_id
            t = transform.transform.translation
            t.x, t.y, t.z = position
            transform.transform.rotation = q
            self.tf.sendTransform(transform)

    def publish_diagnostics(self):
        """Keep communication health available even when no UDP data arrives."""
        age = None if self.last_rx is None else time.monotonic() - self.last_rx
        state = DiagnosticStatus(name='morai_vehicle_state', hardware_id='MORAI Ego Vehicle')
        if self.fault:
            state.level, state.message = DiagnosticStatus.ERROR, self.fault
        elif age is None:
            state.level, state.message = DiagnosticStatus.WARN, 'WAITING_FOR_UDP'
        elif age > self.config['stale_timeout']:
            state.level, state.message = DiagnosticStatus.ERROR, 'STALE: vehicle status lost'
        else:
            state.level, state.message = DiagnosticStatus.OK, 'RECEIVING'
        fields = {'map_id': self.map_id, 'received_packets': self.received,
                  'invalid_packets': self.invalid, 'status_age_seconds': age,
                  'udp_packets':self.udp_packets,'duplicate_packets':self.duplicate_packets,
                  'odometry_samples':self.odom_published,'kernel_dropped_packets':self.kernel_drops,
                  'metadata_errors':self.metadata_errors,'clock_basis':'kernel_host_receipt',
                  'receive_period_s':self.config['receive_period_s'],
                  'pose_source':self.config['pose_source'],'pose_fault':self.pose_fault,'gnss_rejected':self.gnss_rejected}
        state.values = [KeyValue(key=key, value=str(value)) for key, value in fields.items()]
        msg = DiagnosticArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.status = [state]
        self.diagnostics.publish(msg)
        if self.fault:condition=CmdAndPoseVel.MAP_CHANGED
        elif age is None:condition=CmdAndPoseVel.WAITING_FOR_DATA
        elif age>self.config['stale_timeout']:condition=CmdAndPoseVel.STALE
        elif self.pose_fault:condition=CmdAndPoseVel.STALE
        else:condition=CmdAndPoseVel.VALID
        self.publish_vehicle_state(condition,self.pose_fault or state.message)

    def publish_vehicle_state(self,condition,reason):
        state_msg=CmdAndPoseVel()
        state_msg.header.frame_id=self.config['frame_id'];state_msg.child_frame_id=self.config['child_frame_id']
        if self.last_odometry is not None:
            state_msg.header=self.last_odometry.header
            state_msg.pose=self.last_odometry.pose.pose
            state_msg.twist=self.last_odometry.twist.twist
        state_msg.map_id=self.map_id if self.map_id is not None else -1
        state_msg.status_packet_length=self.packet_length
        state_msg.status=condition;state_msg.status_message=reason
        self.state_publisher.publish(state_msg)

    def destroy_node(self):
        """Release the UDP port when the node stops."""
        self.sock.close()
        return super().destroy_node()


def main(args=None):
    """Run the ROS 2 vehicle-state receiver."""
    rclpy.init(args=args)
    node = None
    try:
        node = VehicleStatePublisher()
        morai_spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
