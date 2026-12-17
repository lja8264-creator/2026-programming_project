#!/usr/bin/env python3
"""Parking mode supervisor (stage 1: PREVIEW, sends no vehicle command).

- Parking sign: `parking` detections from the existing sign model (/perception/speed_sign_detections),
  confirmed by repeated frames and only near the known (fixed) sign position.
- Bay search: the 17 RL-parkable bays of the surveyed lot (configs/v18/morai_lot_main.json) are
  checked with raw LiDAR. A bay is FREE only with ground returns inside it (it was actually seen)
  and no object returns; OCCUPIED with object returns; otherwise UNKNOWN (never chosen).
- Choice: FREE bays, preferring ones whose neighbours are also free (tight starts are the RL
  model's weak case).

Topics: /parking/supervisor_status (JSON), /parking/bay_states (MarkerArray).
With --require-confirm (parking GUI, rear_parking/tools/parking_gui.py): instead of starting the RL runner
by itself it publishes the stable free bay on /detected_parking_spots (PoseStamped, mgeo_local, bay
center + heading) and waits in WAIT_USER_CONFIRM. /parking_goal (PoseStamped near that bay) starts the
RL runner on it; /parking/skip_spot (String, bay id) excludes the bay and the search goes on.
With --lap: once the parking sign is confirmed and the road route has stopped the car inside the lot, the RL
parking runner starts in search-lap mode (run_morai_v18_sac.py --lap, path in lot_lap.py: the ring once, then the
ring again into the middle aisle, <= 5 km/h, own UDP 9093 lease + predictive emergency braking). The road stack
cannot drive in the lot (its executor rejects it as OUTSIDE_MAPPED_ROAD). A stable free bay pauses the lap
(/parking/lap_control PAUSE) and is offered; skip -> RESUME; a picked bay (offer accepted or clicked in the GUI)
goes to the runner on /parking/rl_goal, which parks there (aisle approach + SAC) and exits.
With --auto-entrance: the moment the parking sign is confirmed, if the current route does not already enter the
lot (link A2256W000041_0), the lot entrance node (--entrance-xyh, the node that used to be clicked by hand) goes to
the global planner on /mgeo/redirect_goal, which replans from the current pose while driving; path_tracker keeps
the mission running on the announced route (see global_planner.redirect / path_tracker.on_redirect).
Bays seen FREE are remembered (status found_free) until seen OCCUPIED, so the GUI can offer them after passing.
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import os
import signal
import subprocess
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import Point, PoseStamped
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, RoutePlan
from visualization_msgs.msg import Marker, MarkerArray

ROOT = Path(__file__).resolve().parents[1]
LOT = ROOT / 'configs/v18/morai_lot_main.json'


def shrink(poly, margin):
    c = poly.mean(axis=0)
    out = []
    for p in poly:
        v = p - c; n = np.linalg.norm(v)
        out.append(c + v * max(0., (n - margin)) / max(n, 1e-6))
    return np.asarray(out)


def inside_convex(pts, poly):
    """pts (N,2), convex poly (M,2) in either winding."""
    sign = None; mask = np.ones(len(pts), bool)
    area = 0.
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]; area += a[0] * b[1] - b[0] * a[1]
    s = 1. if area > 0 else -1.
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        cross = (b[0] - a[0]) * (pts[:, 1] - a[1]) - (b[1] - a[1]) * (pts[:, 0] - a[0])
        mask &= s * cross >= 0
    return mask


class Bay:
    def __init__(self, item, origin, yaw):
        c, s = math.cos(yaw), math.sin(yaw); R = np.array([[c, -s], [s, c]])
        local = np.asarray(item['polygon'], float)
        self.id = item['id']; self.style = item['parking_style']
        self.poly = local @ R.T + origin
        self.inner = shrink(self.poly, .35)
        self.center = self.poly.mean(axis=0)
        self.heading = float(item['yaw']) + yaw   # bay axis in the map frame
        self.hist = deque(maxlen=15)  # ground hits, object hits, monotonic receipt
        self.state = 'UNKNOWN'

    def reset(self):
        self.hist.clear()
        self.state = 'UNKNOWN'

    def in_range(self, pose, radius):
        return pose is not None and math.hypot(self.center[0] - pose[0], self.center[1] - pose[1]) <= radius

    def observe(self, ground, objects, *, close=True):
        self.hist.append((ground, objects, time.monotonic(), close))
        self.update_state()

    def update_state(self):
        cutoff = time.monotonic() - 1.0
        while self.hist and self.hist[0][2] < cutoff:
            self.hist.popleft()
        recent = list(self.hist)[-5:]
        if sum(close and objects >= 8 for _, objects, _, close in recent) >= 3:
            self.state = 'OCCUPIED'
        elif (len(recent) >= 3 and sum(g for g, _, _, _ in recent) >= 40
              and all(objects <= 2 for _, objects, _, _ in self.hist)
              and all(g > 0 for g, _, _, _ in recent[-3:])):
            self.state = 'FREE'
        else:
            self.state = 'UNKNOWN'


class Supervisor(Node):
    def __init__(self, a):
        super().__init__('parking_supervisor')
        self.a = a
        lot = json.loads(LOT.read_text())
        origin = np.asarray(lot['meta']['world_origin'], float); yaw = float(lot['meta']['world_yaw'])
        self.bays = [Bay(b, origin, yaw) for b in lot['bays']
                     if b['catalog_state'] == 'selectable' and b['parking_style'] in ('perpendicular', 'angled')]
        self.lot_center = np.mean([b.center for b in self.bays], axis=0)
        c, s_ = math.cos(yaw), math.sin(yaw); R = np.array([[c, -s_], [s_, c]])
        self.aisles = [np.asarray(a, float) @ R.T + origin for a in lot['aisle_polygons'][:5]]
        self.cand = None; self.cand_since = None; self.runner = None; self.runner_log = None
        self.park_result = None; self.sign_max_conf = 0.; self.started = time.time(); self.retried = False
        self.state = None; self.mode = 'DRIVE'
        self.sign_hits = deque(maxlen=a.sign_window); self.sign_last = None; self.sign_confirmed_at = None
        self.scans = 0; self.cloud_ms = 0.; self.ground_h = 0.
        best = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CmdAndPoseVel, '/vehicle/state', self.on_state, best)
        self.create_subscription(PointCloud2, '/velodyne_points', self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(String, '/perception/speed_sign_detections', self.on_sign, 10)
        self.status_pub = self.create_publisher(String, '/parking/supervisor_status', 10)
        latch = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.marker_pub = self.create_publisher(MarkerArray, '/parking/bay_states', latch)
        self.offered = None; self.skipped = set(); self.user_goal = None
        if a.require_confirm:
            self.spot_pub = self.create_publisher(PoseStamped, '/detected_parking_spots', 10)
            self.create_subscription(PoseStamped, '/parking_goal', self.on_goal, 10)
            self.create_subscription(String, '/parking/skip_spot', self.on_skip, 10)
        self.lap = None; self.lap_t = 0.; self.lap_note = None; self.controller = None; self.rl_status = None
        self.still_since = None; self.found_free = {}
        self.planner = None; self.entrance_sent = None
        if a.auto_entrance:
            self.create_subscription(String, '/navigation/planner_status', self.on_planner, latch)
            self.redirect_pub = self.create_publisher(PoseStamped, '/mgeo/redirect_goal', 10)
            self.extend_pub = self.create_publisher(PoseStamped, '/mgeo/extend_goal', 10)
            self.route_end = None
            self.create_subscription(RoutePlan, '/planning/route', self.on_route, latch)
        if a.lap:
            self.create_subscription(String, '/navigation/controller_status', self.on_controller, latch)
            self.create_subscription(String, '/parking/rl_selection_status', self.on_rl, latch)
            self.lap_pub = self.create_publisher(String, '/parking/lap_control', 10)
            self.rl_goal_pub = self.create_publisher(PoseStamped, '/parking/rl_goal', 10)
        self.create_timer(.5, self.report)
        # a clicked bay is handed over at once: no waiting for the 0.5 s report tick at each step
        if a.lap: self.create_timer(.05, self.fast_tick)
        self.pause_bay = None
        self.get_logger().info(f'parking supervisor PREVIEW: {len(self.bays)} RL bays, sign '
                               f'{"at " + str(a.sign_xy) if a.sign_xy else "position not set (any place)"}')

    # ---- inputs ----
    def on_state(self, msg):
        self.state = msg if msg.status == CmdAndPoseVel.VALID else None
        self.state_rx = time.monotonic()

    def on_controller(self, msg):
        try: self.controller = json.loads(msg.data)
        except ValueError: pass

    def on_planner(self, msg):
        try: self.planner = json.loads(msg.data)
        except ValueError: pass

    def on_route(self, msg):
        self.route_end = (msg.poses[-1].pose.position.x, msg.poses[-1].pose.position.y) if msg.poses else None

    def lap_start(self):
        """(x, y, heading) where the search-lap path starts: the first point of the path edited in the parking
        GUI (white point), or of the built-in lap. Read again each time: the user may have edited it."""
        import lot_lap
        try: key = lot_lap.USER_PATH.stat().st_mtime_ns
        except OSError: key = None
        if getattr(self, '_lap_start_key', 'none') != key:
            path = lot_lap.build_lap_path()[0]
            k = min(4, len(path) - 1)
            self._lap_start = (float(path[0, 0]), float(path[0, 1]), math.atan2(path[k, 1] - path[0, 1], path[k, 0] - path[0, 0]))
            self._lap_start_key = key
        return self._lap_start

    def lot_node(self):
        """Road-stack goal on the parking sign: --entrance-xyh if given, else the search-lap start."""
        return tuple(self.a.entrance_xyh) if self.a.entrance_xyh else self.lap_start()

    def node_msg(self, x, y, h):
        g = PoseStamped(); g.header.frame_id = 'mgeo_local'; g.header.stamp = self.get_clock().now().to_msg()
        g.pose.position.x, g.pose.position.y = float(x), float(y)
        g.pose.orientation.z, g.pose.orientation.w = math.sin(h / 2), math.cos(h / 2)
        return g

    def entrance_tick(self, p):
        """Parking sign confirmed -> route the road stack to the start of the user's search-lap path (also while
        driving); the lap (the path edited in the GUI) runs from there."""
        if not self.a.auto_entrance or self.sign_confirmed_at is None or self.entrance_sent is not None: return
        if p is None or self.in_lot(p) or self.runner is not None: return
        try: x, y, h = self.lot_node()
        except Exception as exc:
            self.entrance_sent = time.time(); self.get_logger().error(f'parking sign: no lap start ({exc}): no node sent'); return
        pl = self.planner or {}
        end = self.route_end
        if 'A2256W000041_0' in (pl.get('links') or []):
            self.entrance_sent = time.time(); self.get_logger().warning('route already enters the lot: no node needed')
            return
        if end is not None and pl.get('links') and math.hypot(end[0] - x, end[1] - y) <= 3.:
            self.entrance_sent = time.time()
            self.get_logger().warning('parking sign: the route already ends at the search-lap start: no node needed')
            return
        if pl.get('links') and str(pl.get('message', '')).startswith('READY:') and 'redirected' not in str(pl.get('message')):
            # The user picked a route (goal clicks): never replace it. If it ends near the lap start, add the lap
            # start after its end so the car stops there and the user's lap path runs.
            self.entrance_sent = time.time()
            if end is None or math.hypot(end[0] - x, end[1] - y) > 30.:
                self.get_logger().warning(f'parking sign: user route kept ({pl.get("message")}), it ends away from the lot: no node')
                return
            self.extend_pub.publish(self.node_msg(x, y, h))
            self.get_logger().warning(f'parking sign: user route kept -> search-lap start ({x:.2f},{y:.2f}) added after it '
                                      f'on /mgeo/extend_goal')
            return
        self.redirect_pub.publish(self.node_msg(x, y, h)); self.entrance_sent = time.time()
        v = abs(self.state.twist.linear.x) * 3.6 if self.state is not None else float('nan')
        self.get_logger().warning(f'parking sign -> search-lap start ({x:.2f},{y:.2f}) sent on /mgeo/redirect_goal at {v:.0f} km/h')

    def on_rl(self, msg):
        try: self.rl_status = json.loads(msg.data)
        except ValueError: pass

    def lap_set(self, state, note):
        self.lap, self.lap_t, self.lap_note = state, time.time(), note
        self.get_logger().warning(f'parking lap {state}: {note}')

    def lap_control(self, cmd, state, note):
        self.lap_pub.publish(String(data=cmd)); self.lap_set(state, note)

    def send_rl_goal(self, bay_id):
        b = next(b for b in self.bays if b.id == bay_id)
        m = PoseStamped(); m.header.frame_id = 'mgeo_local'; m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = float(b.center[0]), float(b.center[1]); m.pose.orientation.w = 1.
        self.rl_goal_pub.publish(m)
        self.mode = 'PARKING'; self.park_target = bay_id; self.user_goal = None; self.offered = None
        self.lap_set('PARKING', f'bay {bay_id} sent to the RL runner')

    def fast_tick(self):
        if self.lap is not None and self.user_goal is not None:
            self.lap_tick(self.pose(), [])

    def lap_tick(self, p, ranked):
        """Sign seen + stopped in the lot -> RL runner drives the search lap; stop at free bays and offer them."""
        if not self.a.lap or p is None or self.state is None: return
        now = time.time(); v = abs(self.state.twist.linear.x)
        self.still_since = (self.still_since or now) if v < .05 else None
        if self.lap is None:
            at_start = False
            try: ls = self.lap_start(); at_start = math.hypot(p[0] - ls[0], p[1] - ls[1]) <= 5.
            except Exception: pass
            if (self.sign_confirmed_at is not None and (self.in_lot(p) or at_start) and self.still_since is not None
                    and now - self.still_since >= 1. and not (self.controller or {}).get('active')
                    and self.runner is None and now - self.started >= 10. and self.user_goal is None
                    and self.mode not in ('WAIT_USER_CONFIRM', 'PARKING', 'PARKED', 'PARK_FAILED')):
                self.start_runner(None, 'search lap', lap=True)
                self.lap_set('RUNNING', 'RL runner drives the search lap (ring, then middle aisle)')
            return
        if self.runner is None:
            if self.lap != 'ENDED': self.lap_set('ENDED', f'runner finished: {self.park_result}')
            return
        if self.lap in ('PARKING', 'ENDED'): return
        if (self.rl_status or {}).get('status') == 'LAP_DONE' and self.lap == 'RUNNING':
            self.lap_set('DONE', 'search lap finished: waiting for a bay choice')
        ranked = [r for r in ranked if r[1] not in self.skipped]
        if self.lap == 'PAUSED' and v >= .05:
            # Retry a missed stop request until the vehicle actually stops.
            self.lap_pub.publish(String(data='PAUSE'))
            return
        if self.user_goal is not None:              # offer accepted or bay clicked in the GUI
            if self.lap == 'RUNNING': self.lap_control('PAUSE', 'PAUSED', f'bay {self.user_goal} picked: stopping')
            elif v < .05 and self.rl_goal_pub.get_subscription_count():
                self.send_rl_goal(self.user_goal)
            return
        best = ranked[0][1] if ranked else None
        if best != self.cand: self.cand, self.cand_since = best, now
        stable = best is not None  # choose() already requires repeated LiDAR evidence
        if self.lap == 'RUNNING':
            if stable:
                self.mode = 'WAIT_STOP_TO_PARK'; self.pause_bay = best
                self.lap_control('PAUSE', 'PAUSED', f'free bay {best} found: stopping')
            return
        # PAUSED or DONE: offer while stopped. Operator 2026-12-17: once a bay is found the car stays
        # stopped with that offer until "다른 공간 찾기" (skip) or a bay click; it is never withdrawn here.
        if self.offered is not None and self.mode == 'WAIT_USER_CONFIRM':
            self.offer(self.offered); return
        if self.pause_bay is not None and self.pause_bay in self.skipped: self.pause_bay = None
        if v < .05 and (self.pause_bay or best) is not None:
            self.offer(self.pause_bay or best); return
        if self.lap == 'PAUSED' and self.still_since is not None and now - self.lap_t > self.a.confirm_s:
            self.mode = 'DRIVE'; self.cand = None
            self.lap_control('RESUME', 'RUNNING', 'no bay to decide here: search lap resumed')

    def on_goal(self, msg):
        """User accepted a bay: the nearest selectable bay within 2 m of the goal pose."""
        q = np.array([msg.pose.position.x, msg.pose.position.y])
        d, b = min((float(np.linalg.norm(b.center - q)), b) for b in self.bays)
        if d > 2.:
            self.get_logger().warning(f'/parking_goal ({q[0]:.1f},{q[1]:.1f}) is {d:.1f} m from any bay: ignored'); return
        if self.mode not in ('WAIT_USER_CONFIRM', 'DRIVE', 'WAIT_STOP_TO_PARK', 'PARKING_SIGN_CONFIRMED', 'PARKED', 'PARK_FAILED'):
            self.get_logger().warning(f'/parking_goal ignored in mode {self.mode}'); return
        if self.mode in ('PARKED', 'PARK_FAILED'):
            if self.runner is not None: return
            self.mode = 'DRIVE'   # a new click after a finished/failed parking runs the script again
        if b.state == 'OCCUPIED':
            self.get_logger().warning(f'/parking_goal bay {b.id} is now occupied: ignored')
            return
        if b.state != 'FREE' and b.id not in self.found_free and b.id != self.offered:
            self.get_logger().warning(f'/parking_goal bay {b.id} was never seen free: ignored'); return
        self.user_goal = b.id; self.skipped.discard(b.id)
        self.get_logger().warning(f'user accepted bay {b.id}')

    def on_skip(self, msg):
        """"다른 공간 찾기": skip the offered bay and every bay shown blue right now, all at once."""
        bays = {b for b in [msg.data.strip() or self.offered] if b}
        bays |= set(self.found_free) | {b.id for b in self.bays if b.state == 'FREE'}
        if not bays: return
        self.skipped |= bays; self.offered = None; self.cand = None; self.user_goal = None
        if self.mode == 'WAIT_USER_CONFIRM': self.mode = 'DRIVE'
        self.pause_bay = None
        if self.lap == 'PAUSED': self.lap_t = 0.   # next free bay or resume on the next tick
        for b in bays: self.found_free.pop(b, None)
        self.get_logger().warning(f'user skipped bays {sorted(bays)} at once: searching other bays (skipped {sorted(self.skipped)})')

    def offer(self, best):
        """Publish the stable free bay (every tick, so a GUI started later still sees it) and wait."""
        self.mode = 'WAIT_USER_CONFIRM'
        b = next(b for b in self.bays if b.id == best)
        m = PoseStamped(); m.header.frame_id = 'mgeo_local'; m.header.stamp = self.get_clock().now().to_msg()
        m.pose.position.x, m.pose.position.y = float(b.center[0]), float(b.center[1])
        m.pose.orientation.z, m.pose.orientation.w = math.sin(b.heading / 2), math.cos(b.heading / 2)
        self.spot_pub.publish(m)
        if self.offered != best:
            self.get_logger().warning(f'free bay {best} offered on /detected_parking_spots: waiting for the user')
        self.offered = best

    def pose(self):
        s = self.state
        if s is None or time.monotonic() - self.state_rx > .5: return None
        q = s.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return s.pose.position.x, s.pose.position.y, yaw

    def on_sign(self, msg):
        try: ev = json.loads(msg.data)
        except ValueError: return
        allp = [float(d.get('confidence', 0)) for d in ev.get('detections', []) if d.get('class_name') == 'parking']
        if allp: self.sign_max_conf = max(self.sign_max_conf, max(allp))
        dets = [d for d in ev.get('detections', []) if d.get('class_name') == 'parking'
                and float(d.get('confidence', 0)) >= self.a.sign_conf]
        p = self.pose()
        near = True
        if self.a.sign_xy and p is not None:
            near = math.hypot(p[0] - self.a.sign_xy[0], p[1] - self.a.sign_xy[1]) <= self.a.sign_radius
        self.sign_hits.append(bool(dets) and near)
        if dets: self.sign_last = dict(t=round(time.time(), 2), conf=round(max(float(d['confidence']) for d in dets), 3), near=near)
        if self.mode == 'DRIVE' and sum(self.sign_hits) >= self.a.sign_confirm:
            self.mode = 'PARKING_SIGN_CONFIRMED'; self.sign_confirmed_at = time.time()
            self.get_logger().warning(f'PARKING sign confirmed ({sum(self.sign_hits)}/{len(self.sign_hits)} frames) '
                                      f'-> parking mode (preview)')
            self.entrance_tick(self.pose())   # at once, not at the next 0.5 s report

    def on_cloud(self, msg):
        p = self.pose()
        if p is None or msg.header.frame_id != self.a.cloud_frame: return
        x, y, yaw = p
        if math.hypot(x - self.lot_center[0], y - self.lot_center[1]) > self.a.lot_radius:
            return   # far from the lot: no processing
        t0 = time.perf_counter()
        pts = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        if pts.size == 0: return
        pts = pts.astype(np.float64)
        bx = pts[:, 0] + self.a.sensor_x; by = pts[:, 1] + self.a.sensor_y; h = pts[:, 2] + self.a.sensor_z
        rng = np.hypot(bx, by); keep = (rng > 2.5) & (rng < self.a.max_range)
        bx, by, h = bx[keep], by[keep], h[keep]
        c, s = math.cos(yaw), math.sin(yaw)
        wx = x + c * bx - s * by; wy = y + s * bx + c * by
        # Ground height from the scan itself (MORAI cloud z is not exactly sensor_z below the
        # sensor): lower percentile of mid-range returns, where the road dominates.
        mid = (rng[keep] > 4.) & (rng[keep] < 15.)
        if mid.sum() > 200:
            self.ground_h = float(np.percentile(h[mid], 20))
        rel = h - self.ground_h
        ground = np.abs(rel) < .15; obj = (rel > .3) & (rel < 2.2)
        W = np.stack([wx, wy], 1)
        hits_g = []; hits_o = []
        for b in self.bays:
            # Judge a bay only from close range: at 20 m a VLP-16 sees a few ground rings and can
            # call an occupied bay free (seen: bay_15..17 FREE while MORAI showed them taken).
            if not b.in_range(p, self.a.judge_range):
                b.reset()
                continue
            m = np.abs(W[:, 0] - b.center[0]) < 4.
            m &= np.abs(W[:, 1] - b.center[1]) < 4.
            if not m.any():
                b.observe(0, 0)
                continue
            inside = np.zeros(len(W), bool); inside[m] = inside_convex(W[m], b.inner)
            b.observe(int((inside & ground).sum()), int((inside & obj).sum()),
                      close=b.in_range(p, self.a.occupied_range))
            hits_g.append(W[inside & ground][:150]); hits_o.append(W[inside & obj][:300])
        self.last_hits = (np.concatenate(hits_g) if hits_g else np.zeros((0, 2)),
                          np.concatenate(hits_o) if hits_o else np.zeros((0, 2)))
        self.scans += 1; self.cloud_ms = (time.perf_counter() - t0) * 1e3

    # ---- output ----
    def choose(self):
        p = self.pose()
        for b in self.bays:
            if b.in_range(p, self.a.judge_range):
                b.update_state()
                if b.state == 'OCCUPIED' and not b.in_range(p, self.a.occupied_range):
                    b.state = 'UNKNOWN'
            else:
                b.reset()
        free = [b for b in self.bays if b.state == 'FREE']
        def neighbours(b):
            return [o for o in self.bays if o is not b and np.linalg.norm(o.center - b.center) < 3.4]
        scored = []
        for b in free:
            nb = neighbours(b)
            score = .5 * sum(1 for o in nb if o.state == 'FREE') - .5 * sum(1 for o in nb if o.state == 'OCCUPIED')
            # Nearest visible free bay first (short approach, fresh evidence): -1 point per 5 m.
            if p is not None: score -= math.hypot(b.center[0] - p[0], b.center[1] - p[1]) / 5.
            scored.append((round(score, 2), b.id))
        scored.sort(reverse=True)
        return scored

    def in_lot(self, p):
        q = np.array([[p[0], p[1]]])
        return any(inside_convex(q, a)[0] for a in self.aisles)

    def autopark(self, p, ranked):
        """Free bay visible while stopped inside the lot -> hand over to the RL parking runner."""
        if self.runner is not None:
            rc = self.runner.poll()
            if rc is None: return
            # The runner exits 0 after errors too: judge by its last status banner.
            import re
            codes = re.findall(r'\[v1\.8 MORAI \| ([A-Z_0-9]+)\]', Path(self.runner_log.name).read_text(errors='replace'))
            last = codes[-1] if codes else f'EXIT_{rc}'
            self.park_result = last
            self.mode = 'PARKED' if last == 'PARKED_SUCCESS' else 'PARK_FAILED'
            text = Path(self.runner_log.name).read_text(errors='replace')
            if self.mode == 'PARK_FAILED' and '수신 대기' in text and not self.retried:
                self.retried = True; self.mode = 'DRIVE'; self.cand = None
                self.get_logger().warning('runner could not read vehicle state yet: retrying once')
            self.get_logger().warning(f'RL parking runner finished: {self.park_result}')
            self.runner = None
            if self.runner_log: self.runner_log.close(); self.runner_log = None
            return
        if p is None or not ranked:
            self.cand = None
        if not self.a.auto_park or self.mode in ('PARKED', 'PARK_FAILED') or p is None or self.state is None:
            return
        if time.time() - self.started < 10.:
            return   # let the whole stack (DDS discovery, telemetry) come up before handing over
        if self.a.require_confirm:
            ranked = [r for r in ranked if r[1] not in self.skipped]
            if self.user_goal is not None:
                if abs(self.state.twist.linear.x) > .3:
                    self.mode = 'WAIT_STOP_TO_PARK'; return
                self.start_runner(self.user_goal, 'accepted by the user'); return
            if self.offered is not None and self.mode == 'WAIT_USER_CONFIRM':
                # keep the offer (and the stop) until the user skips or picks a bay
                self.offer(self.offered); return
        if not self.in_lot(p) or not ranked:
            self.cand = None; return
        best = ranked[0][1]
        if best != self.cand: self.cand, self.cand_since = best, time.time(); return
        if time.time() - self.cand_since < self.a.confirm_s: return
        if abs(self.state.twist.linear.x) > .3:
            self.mode = 'WAIT_STOP_TO_PARK'; return
        if self.a.require_confirm:
            self.offer(best); return
        self.start_runner(best, f'confirmed {self.a.confirm_s:.0f}s while stopped in the lot')

    def start_runner(self, best, why, lap=False):
        log_dir = ROOT / 'reports' / f'v18_autopark_{int(time.time())}'; log_dir.mkdir(parents=True, exist_ok=True)
        self.runner_log = open(log_dir / 'runner.log', 'a')
        cmd = ([str(ROOT / 'scripts/start_morai_v18_sac.sh'), '--no-rviz', '--lap'] if lap else
               [str(ROOT / 'scripts/start_morai_v18_sac.sh'), '--no-rviz', '--target', best, '--one-shot'])
        self.runner = subprocess.Popen(cmd, cwd=ROOT.parent, stdout=self.runner_log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        if lap:
            self.get_logger().warning(f'{why} -> RL runner --lap (pid {self.runner.pid}, log {log_dir})'); return
        self.mode = 'PARKING'; self.park_target = best; self.user_goal = None; self.offered = None
        self.get_logger().warning(f'Free bay {best} {why} -> RL parking (pid {self.runner.pid}, log {log_dir})')

    def destroy_node(self):
        if self.runner is not None and self.runner.poll() is None:
            try: os.killpg(self.runner.pid, signal.SIGINT); self.runner.wait(10)
            except (ProcessLookupError, subprocess.TimeoutExpired): pass
        super().destroy_node()

    def report(self):
        p = self.pose()
        ranked = self.choose()
        for b in self.bays:   # remember bays seen free until they are seen occupied
            if b.state == 'FREE': self.found_free[b.id] = time.time()
            elif b.state == 'OCCUPIED': self.found_free.pop(b.id, None)
        self.entrance_tick(p)
        self.lap_tick(p, ranked)
        self.autopark(p, ranked)
        d = dict(mode=self.mode, preview=not self.a.auto_park, target=getattr(self, 'park_target', None),
                 park_result=self.park_result, in_lot=None if p is None else bool(self.in_lot(p)),
                 sign_max_conf=round(self.sign_max_conf, 3), pose=None if p is None else [round(p[0], 2), round(p[1], 2)],
                 lot_distance_m=None if p is None else round(math.hypot(p[0] - self.lot_center[0], p[1] - self.lot_center[1]), 1),
                 sign_hits=f'{sum(self.sign_hits)}/{len(self.sign_hits)}', sign_last=self.sign_last,
                 bays={b.id: b.state for b in self.bays}, ranked_free=ranked[:5],
                 chosen=ranked[0][1] if ranked else None, require_confirm=self.a.require_confirm,
                 offered=self.offered, skipped=sorted(self.skipped), sign_confirmed=self.sign_confirmed_at is not None,
                 entrance_sent=self.entrance_sent is not None, lap=self.lap, lap_note=self.lap_note, rl_status=(self.rl_status or {}).get('status'),
                 found_free=sorted(set(self.found_free) - self.skipped), scans=self.scans, cloud_ms=round(self.cloud_ms, 1), ground_h=round(self.ground_h, 2))
        self.status_pub.publish(String(data=json.dumps(d)))
        arr = MarkerArray(); now = self.get_clock().now().to_msg()
        colors = dict(FREE=(0.1, 0.9, 0.2), OCCUPIED=(0.95, 0.15, 0.1), UNKNOWN=(0.6, 0.6, 0.6))
        chosen = getattr(self, 'park_target', None) or d['chosen']
        for i, b in enumerate(self.bays):
            m = Marker(); m.header.frame_id = 'mgeo_local'; m.header.stamp = now
            m.ns = 'parking_bay_state'; m.id = i; m.type = Marker.LINE_STRIP; m.action = Marker.ADD
            m.scale.x = .25 if b.id == chosen else .12; m.pose.orientation.w = 1.
            r, g, bl = (0.2, 0.6, 1.0) if b.id == chosen else colors[b.state]
            m.color.r, m.color.g, m.color.b, m.color.a = r, g, bl, 1.
            for q in list(b.poly) + [b.poly[0]]:
                m.points.append(Point(x=float(q[0]), y=float(q[1]), z=.15))
            t = Marker(); t.header = m.header; t.ns = 'parking_bay_label'; t.id = i; t.type = Marker.TEXT_VIEW_FACING
            t.pose.position.x, t.pose.position.y, t.pose.position.z = float(b.center[0]), float(b.center[1]), .8
            t.pose.orientation.w = 1.; t.scale.z = .8; t.color.r = t.color.g = t.color.b = t.color.a = 1.
            g = sum(h[0] for h in b.hist); o = sum(h[1] for h in b.hist)
            # RViz text cannot draw Hangul: ASCII labels
            t.text = (f'{b.id.replace("angled_", "A").replace("bay_", "B")} {b.state}'
                      + (' <TARGET>' if b.id == chosen else '') + f'\nfloor {g} / object {o}')
            t.scale.z = .7
            arr.markers += [m, t]
        # LiDAR returns that decided the states (latest scan): green = floor inside a bay, red = object
        gpts, opts = getattr(self, 'last_hits', (np.zeros((0, 2)), np.zeros((0, 2))))
        for k, (pts, rgb, z) in enumerate(((gpts, (0.1, 1.0, 0.3), .05), (opts, (1.0, 0.1, 0.1), .6))):
            q = Marker(); q.header.frame_id = 'mgeo_local'; q.header.stamp = now; q.ns = 'parking_bay_hits'; q.id = k
            q.type = Marker.POINTS; q.scale.x = q.scale.y = .12; q.pose.orientation.w = 1.
            q.color.r, q.color.g, q.color.b = rgb; q.color.a = 1.
            q.points = [Point(x=float(a), y=float(b_), z=z) for a, b_ in pts]
            arr.markers.append(q)
        # judging range around the car
        if p is not None:
            c = Marker(); c.header.frame_id = 'mgeo_local'; c.header.stamp = now; c.ns = 'parking_judge_range'; c.id = 0
            c.type = Marker.LINE_STRIP; c.scale.x = .08; c.pose.orientation.w = 1.; c.color.r = c.color.g = 1.; c.color.a = .6
            c.points = [Point(x=p[0] + self.a.judge_range * math.cos(i * math.pi / 30), y=p[1] + self.a.judge_range * math.sin(i * math.pi / 30), z=.1) for i in range(61)]
            arr.markers.append(c)
        self.marker_pub.publish(arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sign-xy', type=float, nargs=2, default=None, help='fixed parking sign position (mgeo_local)')
    ap.add_argument('--sign-radius', type=float, default=60.)
    ap.add_argument('--sign-conf', type=float, default=.5)
    ap.add_argument('--sign-window', type=int, default=5)
    ap.add_argument('--sign-confirm', type=int, default=3)
    ap.add_argument('--lot-radius', type=float, default=90., help='process LiDAR only this close to the lot')
    ap.add_argument('--max-range', type=float, default=22.)
    ap.add_argument('--judge-range', type=float, default=6.5)   # search range (operator 2026-12-17: 6 m, then +0.5 m; was 8, 12)
    ap.add_argument('--occupied-range', type=float, default=6.)
    ap.add_argument('--cloud-frame', default='velodyne')
    ap.add_argument('--auto-park', action=argparse.BooleanOptionalAction, default=True,
                    help='free bay seen while stopped inside the lot -> RL parking')
    ap.add_argument('--confirm-s', type=float, default=2.0)
    ap.add_argument('--require-confirm', action='store_true',
                    help='offer the bay on /detected_parking_spots and park only after /parking_goal (parking GUI)')
    ap.add_argument('--lap', action='store_true',
                    help='after the parking sign, the RL runner drives a search lap (lot_lap.py) and parks on the bay picked')
    ap.add_argument('--auto-entrance', action='store_true',
                    help='on the parking sign, send the lot entrance node on /mgeo/redirect_goal (also while driving)')
    ap.add_argument('--entrance-xyh', type=float, nargs=3, default=None,
                    help='road-stack goal on the parking sign, mgeo_local x y heading (default: start of the search-lap path edited in the GUI)')
    ap.add_argument('--sensor-x', type=float, default=1.07)
    ap.add_argument('--sensor-y', type=float, default=-.01)
    ap.add_argument('--sensor-z', type=float, default=1.33)
    a, ros = ap.parse_known_args()
    rclpy.init(args=ros); n = Supervisor(a)
    try: rclpy.spin(n)
    except (KeyboardInterrupt, ExternalShutdownException): pass
    finally:
        n.destroy_node()
        if rclpy.ok(): rclpy.shutdown()


if __name__ == '__main__':
    main()
