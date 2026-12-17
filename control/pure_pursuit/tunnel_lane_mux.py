#!/usr/bin/env python3
"""Tunnel steering mux: GNSS-denied zone -> Camera-5 lane steering, else pass the planner command.

path_tracker publishes /vehicle/control_cmd_nav (launch remap). This node republishes it on
/vehicle/control_cmd unchanged, except while /localization/gnss_status says the vehicle is in
the GNSS-denied zone (tunnel). There the steering comes from Camera-5 lane pure pursuit and
speed = min(lane curvature/observed-range limit, tunnel_speed_kmh) (lane_owns_speed). The planner
target bounds it only when the planner slows for an obstacle (BRAKING_PREFIX / BLOCKED / local
avoidance / non-NORMAL obstacle decision), follows a lead vehicle, or its status is stale.
The planner's stop/active flags are always kept (traffic, obstacles, safety stay in charge).

Lane loss in the tunnel: hold the last lane angle for lane_hold_s, then fall back to the
planner steering (dead-reckoned pose) with speed capped at fallback_speed_kmh.
Lane detection (heavy, 1920px) and its BEV windows run all the time (detector_always_on, default
true since 2026-12-17); with it false they start ~prestart_m before a zone and stop after it.
"""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import rclpy
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import Bool, String
from rclpy.qos import DurabilityPolicy, QoSProfile
from vehicle_state_interface_msgs.msg import VehicleControl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from app import Inputs  # noqa: E402
from core import Slew  # noqa: E402

TUNNEL_MODES = ('DR_TUNNEL', 'DR_EXIT_WAIT_GNSS')


class TunnelLaneMux(Inputs):
    def __init__(self):
        # Lane pursuit speed profile (curvature / far-range limits) is built for the
        # tunnel speed: camera lane-center following at ~50 km/h.
        args = SimpleNamespace(speed_kmh=50., camera_id=5, drive=True)
        super().__init__('tunnel_lane_mux', args)
        p = self.declare_parameter
        self.tunnel_kmh = float(p('tunnel_speed_kmh', 50.).value)
        self.fallback_kmh = float(p('fallback_speed_kmh', 30.).value)
        self.lane_hold_s = float(p('lane_hold_s', .5).value)
        self.blend_s = float(p('blend_s', 1.0).value)
        self.prestart_m = float(p('prestart_m', 100.).value)   # detector needs ~5 s to warm up
        # Operator 2026-12-17: keep the Camera-5 BEV lane detector (and its camera link) running
        # all the time, so it is warm at the tunnel entrance instead of starting ~100 m before.
        self.detector_always_on = bool(p('detector_always_on', True).value)
        self.rearm_m = float(p('rearm_m', 150.).value)
        # Tunnel exit (operator 2026-12-17): after GNSS returns, gnss_localizer removes the
        # dead-reckoning error gradually (1 m/s); 8-20 m errors left the published pose ~1.4 m off
        # sideways for seconds, and nav steering on it pushed the car off the lane. Keep camera lane
        # steering until that remainder is below exit_release_m (at most exit_hold_max_s).
        self.exit_release_m = float(p('exit_release_m', .5).value)
        self.exit_hold_max_s = float(p('exit_hold_max_s', 15.).value)
        self.last_raw_tunnel = -math.inf; self.exit_hold = False
        self.seen_tunnel = False; self.passed = False
        self.manage_detector = bool(p('manage_detector', True).value)
        self.show_window = bool(p('show_window', True).value)   # Camera-5 BEV / overlay / sliding windows
        self.max_disagree = math.radians(float(p('max_disagree_deg', 6.).value))
        # In the tunnel the planner steering comes from the dead-reckoned pose; the camera
        # lane center is the reference there, so the nav-disagreement veto is off by default.
        self.tunnel_disagree_guard = bool(p('tunnel_disagree_guard', False).value)
        # While the camera lane drives, the dead-reckoned planner sees a drifting cross-track
        # error and keeps re-planning (BRAKING_PREFIX / RETURN) with low targets. Lane speed is
        # then owned here; the planner's stop/inactive and the bridge obstacle cap stay in charge.
        self.lane_owns_speed = bool(p('lane_owns_speed', True).value)
        # Keep the launch parameter accepted for older configurations.
        p('hold_tunnel_speed', False)
        # Approach prepares camera handover; navigation still limits speed.
        self.approach_m = float(p('approach_m', 55.).value)
        output = str(p('output_topic', '/vehicle/control_cmd').value)
        zf = str(p('denied_zones_file', '').value)
        self.zones = []
        if zf and Path(zf).is_file():
            z = json.loads(Path(zf).read_text())
            for item in (z if isinstance(z, list) else [z]):
                pts = [tuple(map(float, q)) for q in item['polygon']]
                self.zones.append(dict(name=item.get('name', 'zone'), polygon=pts,
                                       portals=[tuple(item['entrance']), tuple(item['exit'])]
                                       if 'entrance' in item else pts,
                                       **({'entrance': tuple(item['entrance'])} if 'entrance' in item else {})))
        self.gnss = None; self.gnss_rx = 0.
        self.nav = None; self.nav_rx = 0.
        self.slew = Slew()
        self.authority = 'NAV'          # NAV | LANE | FALLBACK
        self.blend = 0.                 # 0 = nav steering, 1 = lane steering
        self.last_lane_ok = 0.; self.last_tick = time.monotonic()
        self.lane_angle = None; self.lane_reason = 'IDLE'; self.lane_target = None
        self.detector = None; self.detector_log = None
        self.counts = dict(lane_ticks=0, fallback_ticks=0, lane_faults=0, disagree=0)
        self.create_subscription(String, '/localization/gnss_status', self.on_gnss, 10)
        self.create_subscription(VehicleControl, '/vehicle/control_cmd_nav', self.on_nav, 10)
        # Lane-owned tunnel speed honours only obstacle/lead-vehicle slowdowns of the planner.
        self.sel = None; self.sel_rx = 0.; self.ctrl = None; self.ctrl_rx = 0.
        self.create_subscription(String, '/planning/selection_status', self.on_sel, 10)
        self.create_subscription(String, '/navigation/controller_status', self.on_ctrl, 10)
        self.pub = self.create_publisher(VehicleControl, output, 10)
        self.status_pub = self.create_publisher(String, '/tunnel_lane/status', 10)
        # 2026-12-17: the always-on detector cost ~1.8 cores on the highway (merge commits starved).
        # The camera link (receiver) stays up; only the Camera-5 lane processing is gated, and only
        # where the lane is used: tunnel, approach, exit hold, or within prestart_m of a zone.
        self.enable_pub = self.create_publisher(Bool, '/tunnel_lane/detector_enable',
                                                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.processing_wanted = None
        self.create_timer(.05, self.tick)
        self.create_timer(.5, self.report)
        self.create_timer(1., self.manage)
        if self.manage_detector:
            # Wrap the traffic-light labeler (UDP 9202) once, now while parked, instead of
            # restarting it mid-drive when the lane detector starts before the tunnel.
            log = ROOT / 'experiments/camera1_center_follow/logs/tunnel_camera5_share.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            with open(log, 'a') as f:
                subprocess.Popen(['/usr/bin/python3', str(HERE / 'camera5_share.py'), 'ensure'], cwd=ROOT,
                                 stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        self.get_logger().info(f'tunnel lane mux: {len(self.zones)} zone(s), {self.tunnel_kmh:.0f} km/h in tunnel')

    # ---- inputs -------------------------------------------------------------------------------
    def on_gnss(self, msg):
        try: self.gnss = json.loads(msg.data); self.gnss_rx = time.monotonic()
        except ValueError: pass

    def on_sel(self, msg):
        try: self.sel = json.loads(msg.data); self.sel_rx = time.monotonic()
        except ValueError: pass

    def on_ctrl(self, msg):
        try: self.ctrl = json.loads(msg.data); self.ctrl_rx = time.monotonic()
        except ValueError: pass

    CLEAR_PLAN = ('FOLLOW_GLOBAL', 'RETURN_GLOBAL', 'RETURN_GLOBAL_SMOOTH', 'RETURN_GLOBAL_GLOBAL_REFERENCE')

    def lane_speed_cap(self):
        """Tunnel speed the lane may own, or None when the planner's own target must bound it.

        The planner target in the tunnel is mostly the dead-reckoned path's curvature profile and
        the controller acceleration ramp (2026-12-17: lane OK at 50 km/h, car at ~30). Those are
        overridden. Kept: any obstacle slowdown (BRAKING_PREFIX, BLOCKED, local avoidance, an
        obstacle decision other than NORMAL_GLOBAL), lead-vehicle following (traffic limit) and
        stale status (then the planner target stays in charge).
        """
        now = time.monotonic(); sel, ctrl = self.sel, self.ctrl
        if sel is None or ctrl is None or now - self.sel_rx > .6 or now - self.ctrl_rx > .6: return None
        if str(sel.get('published_plan_status')) not in self.CLEAR_PLAN: return None
        decision = (sel.get('obstacle_interaction') or {}).get('decision')
        if decision not in (None, 'NORMAL_GLOBAL'): return None
        src = ctrl.get('speed_limit_sources') or {}
        try:
            traffic = float(src.get('traffic_mps', math.inf)); safety = float(src.get('safety_mps', math.inf))
        except (TypeError, ValueError): return None
        if not (math.isfinite(traffic) and math.isfinite(safety)): return None
        return min(traffic, safety)

    def on_state(self, msg):
        # Idle (no lane detector): keep only the latest state, skip the lane motion history work.
        if self.detector is None and self.authority == 'NAV' and self.blend == 0.:
            self.state = msg; self.state_rx = time.monotonic(); return
        super().on_state(msg)

    def on_nav(self, msg):
        self.nav = msg; self.nav_rx = time.monotonic()
        self.forward()   # forward immediately: no extra latency for the normal path

    def in_tunnel(self):
        g = self.gnss; mono = time.monotonic()
        if g is None or mono - self.gnss_rx > 1.0: self.exit_hold = False; return False
        if bool(g.get('in_denied_zone')) or str(g.get('status', '')).split(':')[0] in TUNNEL_MODES:
            self.last_raw_tunnel = mono; self.exit_hold = False; return True
        rem = g.get('reanchor_remaining_m') or 0.
        self.exit_hold = rem > self.exit_release_m and mono - self.last_raw_tunnel <= self.exit_hold_max_s
        return self.exit_hold

    def approach_active(self):
        if self.approach_m <= 0. or self.state is None or self.passed: return False
        p = self.state.pose.position; q = self.state.pose.orientation
        yaw = math.atan2(2. * (q.w * q.z + q.x * q.y), 1. - 2. * (q.y * q.y + q.z * q.z))
        for z in self.zones:
            if 'entrance' not in z: continue
            dx, dy = z['entrance'][0] - p.x, z['entrance'][1] - p.y; d = math.hypot(dx, dy)
            if d <= self.approach_m and (d < 8. or dx * math.cos(yaw) + dy * math.sin(yaw) > .5 * d): return True
        return False

    def ego_xy(self):
        if self.state is None: return None
        return self.state.pose.position.x, self.state.pose.position.y

    def zone_distance(self):
        xy = self.ego_xy()
        if xy is None or not self.zones: return math.inf
        return min(math.hypot(xy[0] - a, xy[1] - b) for z in self.zones for a, b in z['portals'] + z['polygon'])

    # ---- lane steering ----------------------------------------------------------------------
    def tick(self):
        mono = time.monotonic(); dt = min(.1, max(0., mono - self.last_tick)); self.last_tick = mono
        tunnel = self.in_tunnel()
        speed = float(self.state.twist.linear.x) if self.state is not None else 0.
        ok = False
        approach = not tunnel and self.approach_active()
        if self.detector is None and not tunnel and not approach and self.blend == 0.:
            self.authority = 'NAV'; return
        if (self.detector_always_on and not tunnel and not approach and self.blend == 0.
                and self.zone_distance() > self.prestart_m):
            # detector kept running far from any zone: no lane work, plain pass-through
            self.authority = 'NAV'; self.lane_angle = None; self.slew.reset(); return
        if tunnel or self.detector is not None:
            try:
                _, desired = self.assessment()
                # Guard against a wrong lane pair: the dead-reckoned planner pose is calibrated
                # to a few cm per 100 m, so a large disagreement means the camera is wrong.
                if (self.nav is not None and (self.tunnel_disagree_guard or not tunnel)
                        and abs(desired['angle'] - self.nav.steering_tire_angle) > self.max_disagree):
                    raise ValueError('LANE_NAV_DISAGREE')
                if self.lane_angle is None: self.slew.angle = self.nav.steering_tire_angle if self.nav else 0.
                self.slew.update(desired, dt, self.cfg, speed)
                self.lane_angle = self.slew.angle
                self.lane_target = desired['target_mps']
                self.last_lane_ok = mono; self.lane_reason = 'OK'; ok = True
            except (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError) as e:
                self.lane_reason = str(e)
                if tunnel and self.lane_reason == 'LANE_NAV_DISAGREE': self.counts['disagree'] += 1
                if tunnel: self.counts['lane_faults'] += 1
        held = self.lane_angle is not None and mono - self.last_lane_ok <= self.lane_hold_s
        if not tunnel:
            self.authority = 'APPROACH' if approach else 'NAV'
            if self.blend == 0.: self.lane_angle = None; self.slew.reset()
        elif ok or held:
            self.authority = 'LANE'; self.counts['lane_ticks'] += 1
        else:
            self.authority = 'FALLBACK'; self.counts['fallback_ticks'] += 1
        goal = 1. if self.authority == 'LANE' else 0.
        step = dt / max(self.blend_s, 1e-3)
        self.blend = min(goal, self.blend + step) if goal > self.blend else max(goal, self.blend - step)
        if self.authority != 'NAV': self.forward()

    def forward(self):
        nav = self.nav
        if nav is None or time.monotonic() - self.nav_rx > .5: return   # bridge times out on its own
        out = VehicleControl()
        out.header = nav.header; out.map_id = nav.map_id
        out.stop = nav.stop; out.active = nav.active
        out.target_speed_mps = nav.target_speed_mps; out.steering_tire_angle = nav.steering_tire_angle
        if not self.processing_wanted and self.authority == 'NAV' and self.blend == 0.:
            self.pub.publish(out); return
        out.header.stamp = self.get_clock().now().to_msg()
        cap = self.tunnel_kmh / 3.6
        if nav.stop or not nav.active:
            reason = str((self.ctrl or {}).get('reason', '')) if (self.ctrl and time.monotonic() - self.ctrl_rx <= 1.0) else ''
            road_drift_stop = (
                self.authority in ('LANE', 'FALLBACK')
                and any(tok in reason for tok in ('OUTSIDE_MAPPED_ROAD', 'CURRENT_BODY_OUTSIDE_ROAD', 'OUTSIDE_ROAD', 'EXECUTION_PATH_WINDOW_EXHAUSTED'))
                and not any(tok in reason for tok in ('COLLISION', 'SAFETY', 'EMERGENCY', 'TRAFFIC', 'FINISHED'))
            )
            if road_drift_stop:
                out.stop = False
                out.active = True
                out.target_speed_mps = cap
                self.speed_owner = 'TUNNEL_50_DRIFT_BYPASS'
            else:
                out.stop = True
                out.target_speed_mps = 0.
        elif self.processing_wanted or self.authority in ('LANE', 'FALLBACK', 'APPROACH') or self.blend > 0.:
            out.target_speed_mps = cap
            self.speed_owner = 'TUNNEL_50'
        lane = self.lane_angle if self.lane_angle is not None else nav.steering_tire_angle
        out.steering_tire_angle = self.blend * lane + (1. - self.blend) * nav.steering_tire_angle
        self.pub.publish(out)

    # ---- lane detector lifecycle (CPU) --------------------------------------------------------
    def manage(self):
        if not self.manage_detector: return
        d = self.zone_distance(); tunnel = self.in_tunnel()
        if tunnel: self.seen_tunnel = True
        if self.passed and d > self.rearm_m: self.passed = False
        # Tunnel done (GNSS back, steering handed back): close detector + windows right away.
        if self.seen_tunnel and not tunnel and self.blend == 0.:
            self.seen_tunnel = False; self.passed = True
        needed = tunnel or self.blend > 0. or self.approach_active() or (d <= self.prestart_m and not self.passed)
        if needed != self.processing_wanted:
            self.get_logger().info(f'lane processing {"ON" if needed else "IDLE"} ({d:.0f} m to tunnel)')
        self.processing_wanted = needed
        self.enable_pub.publish(Bool(data=bool(needed)))
        want = self.detector_always_on or needed
        alive = self.detector is not None and self.detector.poll() is None
        if self.detector is not None and not alive:
            self.get_logger().warning(f'lane detector exited ({self.detector.returncode})'); self.detector = None
        if want and self.detector is None:
            log = ROOT / 'experiments/camera1_center_follow/logs/tunnel_lane_detector.log'
            log.parent.mkdir(parents=True, exist_ok=True)
            self.detector_log = open(log, 'a')
            self.detector = subprocess.Popen([str(ROOT / 'run_lane_roi_far.sh'), 'camera_id:=5',
                                              f'show_window:={str(self.show_window).lower()}', 'roi_editor:=false'], cwd=ROOT,
                                             stdout=self.detector_log, stderr=subprocess.STDOUT,
                                             start_new_session=True)
            self.get_logger().info(f'lane detector started ({d:.0f} m to tunnel), pid {self.detector.pid}')
        elif not want and self.detector is not None:
            self.stop_detector(); self.get_logger().info('lane detector + windows stopped (tunnel passed)')

    def stop_detector(self):
        if self.detector is None: return
        try:
            os.killpg(self.detector.pid, signal.SIGINT)
            try: self.detector.wait(5)
            except subprocess.TimeoutExpired: os.killpg(self.detector.pid, signal.SIGTERM); self.detector.wait(3)
        except (ProcessLookupError, subprocess.TimeoutExpired): pass
        self.detector = None
        if self.detector_log: self.detector_log.close(); self.detector_log = None

    def report(self):
        d = dict(authority=self.authority, blend=round(self.blend, 2), in_tunnel=self.in_tunnel(), exit_hold=self.exit_hold,
                 lane=self.lane_reason, lane_angle_deg=None if self.lane_angle is None else round(math.degrees(self.lane_angle), 2),
                 nav_angle_deg=None if self.nav is None else round(math.degrees(self.nav.steering_tire_angle), 2),
                 lane_target_kmh=None if self.lane_target is None else round(self.lane_target * 3.6, 1),
                 detector_running=self.detector is not None, speed_owner=getattr(self, 'speed_owner', None) if self.authority == 'LANE' else None, zone_distance_m=round(min(self.zone_distance(), 1e6), 1),
                 **self.counts)
        self.status_pub.publish(String(data=json.dumps(d)))

    def destroy_node(self):
        self.stop_detector(); super().destroy_node()


def main():
    rclpy.init(); node = TunnelLaneMux()
    try: rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException): pass
    finally:
        node.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__':
    main()
