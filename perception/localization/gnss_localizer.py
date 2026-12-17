"""GNSS + IMU localizer for MORAI (no simulator ground-truth pose is read).

Inputs
  * MORAI GPS sensor  : UDP NMEA ($G?RMC / $G?GGA), default 127.0.0.1:9301
  * MORAI IMU sensor  : UDP '#IMUData$' binary,      default 127.0.0.1:9302
  * wheel speed       : /vehicle/wheel_odometry twist.linear.x (no pose; stands in for
                        the CAN wheel-speed signal of a real car)
Output
  * /localization/gnss_kinematic_state (nav_msgs/Odometry, mgeo_local, base point)
  * /localization/gnss_status (std_msgs/String JSON)

Pose = GPS antenna position (lat/lon -> UTM -> mgeo_local) moved back by the
antenna lever arm, heading from the IMU quaternion. Between 10 Hz fixes the pose
is propagated with wheel speed and IMU yaw; a fix older than ``gps_timeout_s``
or inside a configured GNSS-denied zone (tunnel) makes the output invalid:
nothing is extrapolated through an outage.
"""
from __future__ import annotations

import collections
import json
import math
import socket
import struct
import threading
import time
from pathlib import Path

import rclpy
import rclpy.executors
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)
_EP2 = _E2 / (1 - _E2)
_K0 = 0.9996


def latlon_to_utm(lat_deg, lon_deg, zone):
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    lon0 = math.radians((zone - 1) * 6 - 180 + 3)
    n = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2)
    t = math.tan(lat) ** 2
    c = _EP2 * math.cos(lat) ** 2
    a = math.cos(lat) * (lon - lon0)
    e4, e6 = _E2 ** 2, _E2 ** 3
    m = _A * ((1 - _E2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * lat
              - (3 * _E2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * math.sin(2 * lat)
              + (15 * e4 / 256 + 45 * e6 / 1024) * math.sin(4 * lat)
              - (35 * e6 / 3072) * math.sin(6 * lat))
    x = _K0 * n * (a + (1 - t + c) * a ** 3 / 6 + (5 - 18 * t + t * t + 72 * c - 58 * _EP2) * a ** 5 / 120) + 500000.0
    y = _K0 * (m + n * math.tan(lat) * (a * a / 2 + (5 - t + 9 * c + 4 * c * c) * a ** 4 / 24
                                        + (61 - 58 * t + t * t + 600 * c - 330 * _EP2) * a ** 6 / 720))
    return x, y


def _nmea_deg(v, hemi):
    d = int(float(v) / 100)
    deg = d + (float(v) - 100 * d) / 60.0
    return -deg if hemi in ('S', 'W') else deg


def parse_nmea(data):
    out = {}
    for line in data.decode('ascii', 'ignore').replace('\r', '\n').split('\n'):
        f = line.strip().split('*')[0].split(',')
        if len(f) < 7 or not f[0].startswith('$'):
            continue
        try:
            if f[0].endswith('RMC') and f[2] == 'A' and f[3] and f[5]:
                out.update(lat=_nmea_deg(f[3], f[4]), lon=_nmea_deg(f[5], f[6]))
            elif f[0].endswith('GGA') and f[2] and f[4] and int(f[6] or 0) > 0:
                out.setdefault('lat', _nmea_deg(f[2], f[3]))
                out.setdefault('lon', _nmea_deg(f[4], f[5]))
        except ValueError:
            continue
    return out if 'lat' in out else None


def parse_imu(data):
    # MORAI R1: '#IMUData$'(9) + len(4) + aux(12) + 11 doubles:
    # [0] reserved, [1:5] quaternion w,x,y,z, [5:8] gyro, [8:11] accel
    if not data.startswith(b'#IMUData$') or len(data) < 25 + 88:
        return None
    v = struct.unpack_from('<11d', data, 25)
    qw, qx, qy, qz = v[1:5]
    if not all(math.isfinite(x) for x in v) or abs(math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) - 1) > .02:
        return None
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)), v[7], (qw, qx, qy, qz)


def point_in_polygon(x, y, poly):
    inside = False
    for i in range(len(poly)):
        x1, y1 = poly[i]; x2, y2 = poly[(i + 1) % len(poly)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def rotate_yaw(yaw, rate, q, off):
    """(yaw, rate, quat) with the attitude rotated by `off` about the world z axis."""
    if not off:
        return yaw, rate, q
    qw, qx, qy, qz = q; c, s = math.cos(off / 2), math.sin(off / 2)
    return wrap(yaw + off), rate, (c * qw - s * qz, c * qx - s * qy, c * qy + s * qx, c * qz + s * qw)


class GnssLocalizer(Node):
    def __init__(self):
        super().__init__('gnss_localizer')
        p = self.declare_parameter
        self.bind_ip = p('bind_ip', '127.0.0.1').value
        self.gps_port = int(p('gps_port', 9301).value)
        self.imu_port = int(p('imu_port', 9302).value)
        # GPS antenna mount in the vehicle frame (MORAI sensor setup: x fwd, y left, z up)
        # antenna_y_m 0.005 -> -0.045 (2026-12-16, user request): estimate shifts 5 cm left, so the car drives 5 cm further right.
        self.lever = (float(p('antenna_x_m', 1.400).value), float(p('antenna_y_m', -0.045).value),
                      float(p('antenna_z_m', 1.153).value))
        self.gps_timeout = float(p('gps_timeout_s', .35).value)
        self.imu_timeout = float(p('imu_timeout_s', .2).value)
        self.rate = float(p('publish_hz', 25.).value)
        self.frame_id = p('frame_id', 'mgeo_local').value
        self.child_frame_id = p('child_frame_id', 'base_link').value
        info = Path(p('global_info', '').value or '')
        if not info.is_file():
            from ament_index_python.packages import get_package_share_directory
            info = Path(get_package_share_directory('morai_navigation')) / 'maps/katri/global_info.json'
        gi = json.loads(info.read_text())
        self.origin = (float(gi['local_origin_in_global'][0]), float(gi['local_origin_in_global'][1]))
        crs = gi.get('global_coordinate_system', '')
        self.zone = int(crs.split('+zone=')[1].split()[0]) if '+zone=' in crs else 52
        # GNSS-denied zones (e.g. tunnels): file with {"polygon": [[x,y],...]} or a list of such zones,
        # in mgeo_local. Membership is decided from the vehicle's own estimate, never from GPS.
        self.denied = []
        zf = p('denied_zones_file', '').value
        if zf:
            z = json.loads(Path(zf).read_text())
            for item in (z if isinstance(z, list) else [z]):
                self.denied.append([(float(a), float(b)) for a, b in item['polygon']])
        self.gap_dr_s = float(p('max_gap_dead_reckoning_s', 1.0).value)
        self.zone_dr_s = float(p('max_zone_dead_reckoning_s', 40.).value)
        self.zone_dr_m = float(p('max_zone_dead_reckoning_m', 400.).value)
        # Fraction of each GNSS innovation applied to the dead-reckoned estimate.
        # 1.0 = old behaviour (estimate jumps to every fix). Below 1, the 5-14 cm
        # fix-to-fix steps are smoothed; innovations above position_snap_m
        # (teleport, reacquisition) are still applied in full at once.
        self.pos_gain = float(p('gnss_position_gain', 1.0).value)
        self.snap_m = float(p('position_snap_m', 1.0).value)
        if not (0. < self.pos_gain <= 1.) or not self.snap_m > 0.:
            raise ValueError('gnss_position_gain must be in (0, 1] and position_snap_m > 0')
        self.innov_n = 0; self.innov_sum = 0.; self.innov_max = 0.; self.snaps = 0
        # IMU heading trails the true heading by ~0.056 s (fit vs MORAI truth, 2026-12-15);
        # 3.4 deg in a 35 deg/s turn put the body 'outside the road'. Extrapolate the
        # heading by its own measured rate over this latency (+ packet age). 0 = off.
        self.heading_latency = float(p('heading_latency_s', 0.).value)
        if not 0. <= self.heading_latency <= .2:
            raise ValueError('heading_latency_s must be in [0, 0.2]')
        self.yaw_hist = collections.deque(); self.yaw_rate_est = 0.

        self.lock = threading.Lock()
        self.fix = None        # (rx_mono, x_base, y_base) last accepted GNSS fix
        self.imu = None        # (rx_mono, yaw, yaw_rate, quat)
        self.speed = None      # (rx_mono, v)
        self.est = None        # (mono, x, y) propagated estimate
        self.in_zone = False
        self.zone_entry = None  # (mono, travelled_m)
        self.travelled = 0.
        self.last_exit_jump = None
        self.counts = dict(gps=0, imu=0, gps_ignored_zone=0, zone_entries=0)
        # Dead-reckoning calibration learned from GNSS while it is available:
        # travel direction differs from IMU heading by a nearly constant angle (MORAI: about -1.35 deg),
        # and wheel speed may be scaled. 1.35 deg over a 120 m tunnel is 2.8 m sideways.
        # MORAI travel direction vs IMU yaw: measured -1.35 deg (p5..p95 -1.48..-1.08) over a full drive.
        self.bias_prior = math.radians(float(self.declare_parameter('course_bias_prior_deg', -1.35).value))
        self.course_bias = self.bias_prior; self.speed_scale = 1.0
        self.bias_buf = collections.deque(); self.bias_updates = 0
        # After the zone, the dead-reckoning error is removed gradually (path_tracker treats a
        # >2 m step as a reposition and stops for a fresh plan).
        self.reanchor_rate = float(self.declare_parameter('reanchor_rate_mps', 1.0).value)
        self.corr = None     # (t, ex, ey): published = gps-anchored estimate + decaying offset
        # Tunnel exit (2026-12-17): the dead-reckoned estimate can leave the zone polygon ~10 m before
        # the car does. The first fix then re-anchors inside the polygon, the zone was re-entered and
        # the next reacquisition overwrote the still-decaying offset: a 7.6 m step in the published
        # pose, a reroute and a stop off the lane. Now a reacquisition keeps the remaining offset
        # (published pose stays continuous) and the zone is not re-entered for zone_reentry_hold_s
        # after a fix, since GNSS has just been shown to work there.
        self.reentry_hold_s = float(self.declare_parameter('zone_reentry_hold_s', 3.0).value)
        self.reacquired_at = None
        self.shadow = None   # (along, left) error of the dead-reckoned pose vs the ignored GPS, in the zone
        self.cal_dist = 0.; self.cal_wheel = 0.; self.cal_n = 0
        # Heading guard: after a MORAI teleport the IMU keeps its pre-teleport heading until the car
        # moves. Detect the GPS jump, take the map lane heading while stationary, and hand back to the
        # IMU once it agrees with the GNSS travel direction.
        self.lanes = []
        try:
            for link in json.loads((info.parent / 'link_set.json').read_text()):
                pts = [(float(q[0]), float(q[1])) for q in link['points']]
                if len(pts) >= 2:
                    self.lanes.append(pts)
        except (OSError, ValueError, KeyError) as e:
            self.get_logger().warning(f'heading guard: no lane map ({e})')
        self.yaw_offset = 0.; self.heading_source = 'IMU'; self.need_check = True
        self.imu_raw = None; self.check_raw = None; self.last_antenna = None
        self.course_buf = collections.deque(); self.teleports = 0; self.refreshes = 0
        self.prev_fix = None

        self.pub = self.create_publisher(Odometry, '/localization/gnss_kinematic_state', 50)
        self.status_pub = self.create_publisher(String, '/localization/gnss_status', 10)
        self.create_subscription(Odometry, '/vehicle/wheel_odometry', self.on_wheel, qos_profile_sensor_data)
        self.socks = []
        for port in (self.gps_port, self.imu_port):
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind((self.bind_ip, port)); s.settimeout(.2)
            self.socks.append(s)
            threading.Thread(target=self.rx_loop, args=(s,), daemon=True).start()
        self.create_timer(1. / self.rate, self.tick)
        self.create_timer(.2, self.report)
        self.last_status = None
        self.get_logger().info(f'GNSS {self.bind_ip}:{self.gps_port} IMU :{self.imu_port} lever={self.lever} '
                               f'zones={len(self.denied)} UTM{self.zone}')

    def on_wheel(self, msg):
        with self.lock:
            self.speed = (time.monotonic(), float(msg.twist.twist.linear.x))

    def rx_loop(self, sock):
        while rclpy.ok():
            try:
                data, _ = sock.recvfrom(65535)
            except (socket.timeout, OSError):
                continue
            now = time.monotonic()
            if data[:1] == b'$':
                g = parse_nmea(data)
                if g is None:
                    continue
                with self.lock:
                    imu, zone, est = self.imu, self.in_zone, self.est
                if imu is None or now - imu[0] > self.imu_timeout:
                    continue
                ux, uy = latlon_to_utm(g['lat'], g['lon'], self.zone)
                ax, ay = ux - self.origin[0], uy - self.origin[1]
                # rotate the 3D lever arm by the full IMU attitude (roll/pitch matter: 1.15 m mast)
                qw, qx, qy, qz = imu[3]; lx, ly, lz = self.lever
                rx = (1 - 2 * (qy * qy + qz * qz)) * lx + 2 * (qx * qy - qw * qz) * ly + 2 * (qx * qz + qw * qy) * lz
                ry = 2 * (qx * qy + qw * qz) * lx + (1 - 2 * (qx * qx + qz * qz)) * ly + 2 * (qy * qz - qw * qx) * lz
                bx, by = ax - rx, ay - ry
                if zone:   # GPS is switched off inside the denied zone: diagnostics only, never used
                    with self.lock:
                        self.counts['gps_ignored_zone'] += 1
                        e = self.est
                        if e is not None:
                            ex, ey, yaw = e[1] - bx, e[2] - by, imu[1]
                            self.shadow = (round(math.cos(yaw) * ex + math.sin(yaw) * ey, 3),
                                           round(-math.sin(yaw) * ex + math.cos(yaw) * ey, 3))
                    continue
                if self.heading_guard(now, ax, ay):
                    with self.lock:
                        imu = self.imu
                    qw, qx, qy, qz = imu[3]
                    rx = (1 - 2 * (qy * qy + qz * qz)) * lx + 2 * (qx * qy - qw * qz) * ly + 2 * (qx * qz + qw * qy) * lz
                    ry = 2 * (qx * qy + qw * qz) * lx + (1 - 2 * (qx * qx + qz * qz)) * ly + 2 * (qy * qz - qw * qx) * lz
                    bx, by = ax - rx, ay - ry
                with self.lock:
                    reanchor = False
                    if self.zone_entry is not None and est is not None:
                        # first fix after the zone: record the dead-reckoning error, then re-anchor
                        self.last_exit_jump = round(math.hypot(bx - est[1], by - est[2]), 3)
                        rx_, ry_ = self.corr_remaining(now)
                        self.corr = (now, est[1] - bx + rx_, est[2] - by + ry_)
                        self.reacquired_at = now
                        self.zone_entry = None; reanchor = True
                        self.get_logger().info(f'GNSS reacquired after zone; dead-reckoning error {self.last_exit_jump} m')
                    self.counts['gps'] += 1
                    self.calibrate(now, bx, by, imu)
                    self.fix = (now, bx, by)
                    e, spd, imu_now = self.est, self.speed, self.imu
                    if (not reanchor and self.pos_gain < 1. and e is not None and spd is not None
                            and imu_now is not None and now - spd[0] <= .3):
                        # Propagate the estimate to this fix, then apply part of the innovation.
                        dt = max(0., now - e[0]); course = imu_now[1] + self.course_bias
                        v = spd[1] * self.speed_scale
                        px = e[1] + v * math.cos(course) * dt; py = e[2] + v * math.sin(course) * dt
                        ix, iy = bx - px, by - py; mag = math.hypot(ix, iy)
                        self.innov_n += 1; self.innov_sum += mag; self.innov_max = max(self.innov_max, mag)
                        if mag <= self.snap_m:
                            self.est = (now, px + self.pos_gain * ix, py + self.pos_gain * iy)
                        else:
                            self.snaps += 1; self.est = (now, bx, by)
                    else:
                        self.est = (now, bx, by)
            else:
                r = parse_imu(data)
                if r is not None:
                    with self.lock:
                        self.imu_raw = (now, r[0]); self.counts['imu'] += 1
                        if (self.heading_source == 'MAP_LANE' and self.check_raw is not None
                                and abs(wrap(r[0] - self.check_raw)) > math.radians(5)):
                            # The stale post-teleport IMU heading just refreshed (car started moving):
                            # drop the map offset on this very packet, never apply it to the new heading.
                            self.yaw_offset = 0.; self.heading_source = 'IMU'; self.need_check = True
                            self.refreshes += 1
                        self.imu = (now,) + rotate_yaw(r[0], r[1], r[2], self.yaw_offset)
                        h = self.yaw_hist; yaw_now = self.imu[1]
                        if h and (now - h[-1][0] > .2 or abs(wrap(yaw_now - h[-1][1])) > math.radians(10)):
                            h.clear(); self.yaw_rate_est = 0.
                        h.append((now, yaw_now))
                        while h and now - h[0][0] > .15:
                            h.popleft()
                        if len(h) >= 2 and now - h[0][0] >= .05:
                            rate = wrap(yaw_now - h[0][1]) / (now - h[0][0])
                            self.yaw_rate_est = rate if abs(rate) <= 1.5 else 0.

    def calibrate(self, now, bx, by, imu):
        """Learn course-minus-heading bias and wheel-speed scale between consecutive GNSS fixes (lock held)."""
        prev, spd = self.prev_fix, self.speed
        self.prev_fix = (now, bx, by)
        if prev is None or spd is None or now - spd[0] > .3:
            return
        dt = now - prev[0]; d = math.hypot(bx - prev[1], by - prev[2])
        if not (.05 < dt < .3) or spd[1] < 3. or d < .3:
            return
        if self.heading_source == 'IMU':
            self.update_course_bias(bx, by, imu[1], now)
        decay = math.exp(-dt / 30.)
        self.cal_dist = self.cal_dist * decay + d; self.cal_wheel = self.cal_wheel * decay + spd[1] * dt
        self.cal_n += 1
        if self.cal_n >= 50 and self.cal_wheel > 50.:
            self.speed_scale = min(1.08, max(.92, self.cal_dist / self.cal_wheel))

    def set_offset(self, off, source, why):
        with self.lock:
            if self.imu is not None:
                raw_yaw, _, raw_q = rotate_yaw(self.imu[1], 0., self.imu[3], -self.yaw_offset)
                self.imu = (self.imu[0],) + rotate_yaw(raw_yaw, self.imu[2], raw_q, off)
            self.yaw_offset = off; self.heading_source = source
            self.yaw_hist.clear(); self.yaw_rate_est = 0.
        self.get_logger().warning(f'heading source {source}: offset {math.degrees(off):+.1f} deg ({why})')

    def lane_heading(self, ax, ay):
        """Heading of the lane the car stands on: the candidate whose lever-corrected base lies on it."""
        lx, ly = self.lever[0], self.lever[1]; best = None
        for pts in self.lanes:
            for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
                if abs(ax - x0) > 30 or abs(ay - y0) > 30:
                    continue
                vx, vy = x1 - x0, y1 - y0; L2 = vx * vx + vy * vy
                if L2 < 1e-6:
                    continue
                h = math.atan2(vy, vx)
                bx = ax - (math.cos(h) * lx - math.sin(h) * ly); by = ay - (math.sin(h) * lx + math.cos(h) * ly)
                t = max(0., min(1., ((bx - x0) * vx + (by - y0) * vy) / L2))
                d = math.hypot(bx - x0 - t * vx, by - y0 - t * vy)
                if best is None or d < best[0]:
                    best = (d, h)
        return best

    def heading_guard(self, now, ax, ay):
        """Returns True when the yaw offset changed (caller recomputes the lever arm)."""
        with self.lock:
            spd, raw, last = self.speed, self.imu_raw, self.last_antenna
            self.last_antenna = (now, ax, ay)
        if raw is None:
            return False
        v = abs(spd[1]) if spd is not None and now - spd[0] < .5 else 0.
        if last is not None:
            dt = max(now - last[0], .1); d = math.hypot(ax - last[1], ay - last[2])
            if d > 3. + 1.5 * v * dt:
                self.teleports += 1; self.need_check = True; self.course_buf.clear()
                self.get_logger().warning(f'GPS jumped {d:.1f} m in {dt:.2f} s: teleport, checking heading')
        if v < .5:
            self.course_buf.clear()
            if (self.heading_source != 'IMU' and self.check_raw is not None
                    and abs(wrap(raw[1] - self.check_raw)) > math.radians(5)):
                self.need_check = True   # the IMU refreshed while standing
            if self.need_check:
                self.need_check = False; self.check_raw = raw[1]
                lane = self.lane_heading(ax, ay)
                if lane is None or lane[0] > 1.0:
                    if self.heading_source != 'IMU':
                        self.set_offset(0., 'IMU', 'not on a mapped lane'); return True
                    return False
                err = wrap(lane[1] - (raw[1] + self.course_bias))
                if abs(err) > math.radians(20):
                    self.set_offset(err, 'MAP_LANE', f'IMU {math.degrees(raw[1]):.1f} vs lane {math.degrees(lane[1]):.1f} deg'); return True
                if self.heading_source != 'IMU':
                    self.set_offset(0., 'IMU', 'IMU agrees with lane'); return True
            return False
        # Moving: compare raw IMU with the GNSS travel direction over a >= 4 m straight chord.
        buf = self.course_buf; buf.append((now, ax, ay, raw[1]))
        while len(buf) > 2 and math.hypot(ax - buf[1][1], ay - buf[1][2]) >= 4.:
            buf.popleft()
        t0, x0, y0, r0 = buf[0]
        if v < 2. or math.hypot(ax - x0, ay - y0) < 4. or now - t0 > 3.:
            return False
        if max(abs(wrap(q[3] - r0)) for q in buf) > math.radians(1.5):
            return False
        need = wrap(math.atan2(ay - y0, ax - x0) - self.course_bias - (r0 + wrap(raw[1] - r0) / 2))   # circular mean: r0=+179.9, raw=-179.9 must average to 180, not 0
        if self.heading_source != 'IMU':
            if abs(need) < math.radians(5):
                self.set_offset(0., 'IMU', 'IMU agrees with GNSS travel direction'); return True
            if abs(wrap(need - self.yaw_offset)) > math.radians(5):
                self.set_offset(need, 'GNSS_COURSE', 'map heading disagreed with travel'); return True
        elif abs(need) > math.radians(10):
            self.set_offset(need, 'GNSS_COURSE', f'IMU off travel direction by {math.degrees(need):.1f} deg'); return True
        return False

    def update_course_bias(self, bx, by, yaw, now):
        """Course-minus-yaw over >= 8 m straight chords only (short 0.1 s chords are GNSS-noise dominated)."""
        buf = self.bias_buf
        if buf and now - buf[-1][0] > .5:
            buf.clear()
        buf.append((now, bx, by, yaw))
        while len(buf) > 2 and math.hypot(bx - buf[1][1], by - buf[1][2]) >= 8.:
            buf.popleft()
        t0, x0, y0, yaw0 = buf[0]
        if math.hypot(bx - x0, by - y0) < 8. or now - t0 > 5.:
            return
        dev = [math.atan2(math.sin(q[3] - yaw0), math.cos(q[3] - yaw0)) for q in buf]
        if max(dev) - min(dev) > math.radians(.5):
            return   # turning: chord direction is not the travel direction
        meas = math.atan2(by - y0, bx - x0) - (yaw0 + sum(dev) / len(dev))
        meas = math.atan2(math.sin(meas), math.cos(meas))
        if abs(meas - self.bias_prior) > math.radians(2.):
            return
        self.course_bias += .05 * (meas - self.course_bias); self.bias_updates += 1

    def corr_remaining(self, now):
        """Part of the post-zone offset not yet removed at `now` (x, y), as tick() would apply it."""
        c = self.corr
        if c is None:
            return 0., 0.
        mag = math.hypot(c[1], c[2]); left = mag - self.reanchor_rate * (now - c[0])
        if left <= 0 or mag < 1e-6:
            return 0., 0.
        return c[1] * left / mag, c[2] * left / mag

    def state(self, now):
        with self.lock:
            fix, imu, est, spd = self.fix, self.imu, self.est, self.speed
        if imu is None or now - imu[0] > self.imu_timeout:
            return None, 'IMU_TIMEOUT'
        if spd is None or now - spd[0] > .3:
            return None, 'WHEEL_SPEED_TIMEOUT'
        if est is None or fix is None:
            return None, 'WAIT_GNSS'
        dt = max(0., now - est[0])
        if self.heading_latency > 0.:
            delta = max(-math.radians(5), min(math.radians(5), self.yaw_rate_est * (self.heading_latency + max(0., now - imu[0]))))
            imu = (imu[0],) + rotate_yaw(imu[1], imu[2], imu[3], delta)
        course = imu[1] + self.course_bias
        v = spd[1] * self.speed_scale
        x = est[1] + v * math.cos(course) * dt
        y = est[2] + v * math.sin(course) * dt
        zone = any(point_in_polygon(x, y, poly) for poly in self.denied)
        if (zone and not self.in_zone and self.reacquired_at is not None
                and now - self.reacquired_at < self.reentry_hold_s):
            zone = False
        with self.lock:
            if self.est is est:
                self.est = (now, x, y)
            self.travelled += abs(spd[1]) * dt
            if zone and not self.in_zone:
                self.zone_entry = (now, self.travelled); self.counts['zone_entries'] += 1
                self.get_logger().info('Entered GNSS-denied zone: GPS off, dead reckoning')
            elif not zone and self.in_zone:
                self.get_logger().info('Left GNSS-denied zone: waiting for GPS')
            self.in_zone = zone
            entry = self.zone_entry
        if entry is not None:
            # inside the zone or just after it, before the first GPS fix
            if now - entry[0] > self.zone_dr_s or self.travelled - entry[1] > self.zone_dr_m:
                return None, 'DEAD_RECKONING_LIMIT'
            mode = 'DR_TUNNEL' if zone else 'DR_EXIT_WAIT_GNSS'
            if not zone and now - fix[0] > self.zone_dr_s:
                return None, 'GNSS_NOT_REACQUIRED'
            return (x, y, imu, spd[1], self.travelled - entry[1]), mode
        age = now - fix[0]
        if age > self.gap_dr_s:
            return None, 'GNSS_TIMEOUT'
        return (x, y, imu, spd[1], age * abs(spd[1])), ('GNSS' if age <= self.gps_timeout else 'DR_GNSS_GAP')

    def tick(self):
        now = time.monotonic()
        st, mode = self.state(now)
        self.last_status = mode
        if st is None:
            return
        x, y, imu, v, drift_basis = st
        c = self.corr
        if c is not None:
            mag = math.hypot(c[1], c[2]); left = mag - self.reanchor_rate * (now - c[0])
            if left <= 0 or mag < 1e-6:
                self.corr = None
            else:
                x += c[1] * left / mag; y += c[2] * left / mag
        qw, qx, qy, qz = imu[3]
        m = Odometry()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = self.frame_id; m.child_frame_id = self.child_frame_id
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        o = m.pose.pose.orientation
        o.w, o.x, o.y, o.z = qw, qx, qy, qz
        m.twist.twist.linear.x = v; m.twist.twist.angular.z = imu[2]
        # GNSS ~5 cm; dead reckoning grows ~1 % of distance travelled since the last fix
        sigma = .05 + .01 * drift_basis
        m.pose.covariance[0] = m.pose.covariance[7] = sigma ** 2
        m.pose.covariance[35] = math.radians(.2) ** 2
        self.pub.publish(m)

    def report(self):
        with self.lock:
            d = dict(status=self.last_status, in_denied_zone=self.in_zone, last_exit_jump_m=self.last_exit_jump,
                     course_bias_deg=None if self.course_bias is None else round(math.degrees(self.course_bias), 3),
                     speed_scale=round(self.speed_scale, 4), bias_updates=self.bias_updates,
                     shadow_dr_minus_gps_along_left_m=self.shadow, heading_source=self.heading_source,
                     heading_offset_deg=round(math.degrees(self.yaw_offset), 2), teleports=self.teleports, imu_refreshes=self.refreshes,
                     position_gain=self.pos_gain, innovation_mean_m=round(self.innov_sum / self.innov_n, 4) if self.innov_n else None,
                     innovation_max_m=round(self.innov_max, 3), position_snaps=self.snaps,
                     reanchor_remaining_m=round(math.hypot(*self.corr_remaining(time.monotonic())), 3), **self.counts)
        self.status_pub.publish(String(data=json.dumps(d)))


def main(args=None):
    rclpy.init(args=args)
    node = GnssLocalizer()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
