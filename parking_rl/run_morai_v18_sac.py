#!/usr/bin/env python3
"""Live MORAI ROS 2 + UDP Operational Runner & RViz Bay Selector for Parking v1.8 Pure SAC (Model C 3.0M).

Features:
  - Loads v1.8 [512, 512, 256] Pure SAC Model C (`pure_sac_model_C_net512_3.00M_seed_105.zip`, 2.0M→3.0M polish) by default.
  - Subscribes to live MORAI ROS 2 topics (`/vehicle/state`, `/vehicle/parking_telemetry`, `/safety/current_obstacles`)
    and RViz `2D Goal Pose` (`/parking/rl_goal`, `/parking/rl_clicked_point`).
  - Publishes all 17 selectable rear-parkable bays (`angled_01..11`, `bay_15..17`, `bay_19..21`) in CYAN to `/parking/rl_bays`,
    predicted Pure SAC trajectory in PURPLE to `/parking/rl_ppo_prediction`, and (only when starting far across the lot
    outside the local bay aisle and `--pure-sac-only` is not set) aisle approach path in BLUE to `/parking/rl_path`.
  - Uses independent 50 Hz UDP heartbeat thread sending `#MoraiCtrlCmd$` packets to `127.0.0.1:9093` with fail-safe brake latch,
    auto-verified MORAI steering scale (`36.25 deg` vs `45.0 deg`), stopped gear-shift acknowledgement (`P/D/R`),
    v1.8 `MoraiOperationalParkingRuntime` (`10 Hz` policy + `100 Hz` GearFSM + `PredictiveSafetyMonitor` + `PARKING_COMPLETED_HOLD`).
"""
from __future__ import annotations

import argparse
import fcntl
import heapq
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from typing import Any

import numpy as np
import shapely
from stable_baselines3 import SAC

# IMPORTANT: Import gym_env before safety.monitor to avoid circular import
from parking_v18.config import load_v18_config
from parking_v18.envs.core_sim import OperationalEstimate
from parking_v18.envs.gym_env import ParkingV18Env
from parking_v18.geometry.collision import TargetBayCollisionScene
from parking_v18.geometry.lot_map import ObstacleSpec, ParkingBay, ParkingLotLayout
from parking_v18.morai.operational_adapter import MoraiOperationalParkingRuntime
from parking_v18.safety.monitor import PredictiveSafetyMonitor, SafetyMonitorConfig
from parking_v18.vehicle.kinematics import VehicleParams, VehicleState, body_polygon, wrap_angle

DEFAULT_MODEL_C = (
    Path(__file__).resolve().parents[1]
    / "saved_releases"
    / "v18_pure_sac_net512_3000k_20261215"
    / "checkpoints"
    / "pure_sac_model_C_net512_3.00M_seed_105.zip"
)
LOT_JSON_PATH = Path(__file__).resolve().parents[1] / "configs" / "v18" / "morai_lot_main.json"


def _rotation_2d(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def world_to_lot(wx: float, wy: float, wyaw_rad: float, origin: np.ndarray, lot_yaw: float) -> tuple[float, float, float]:
    lxy = (np.array([wx, wy], dtype=np.float64) - origin) @ _rotation_2d(lot_yaw)
    return float(lxy[0]), float(lxy[1]), wrap_angle(wyaw_rad - lot_yaw)


def lot_to_world(lx: float, ly: float, lyaw_rad: float, origin: np.ndarray, lot_yaw: float) -> tuple[float, float, float]:
    wxy = np.array([lx, ly], dtype=np.float64) @ _rotation_2d(lot_yaw).T + origin
    return float(wxy[0]), float(wxy[1]), wrap_angle(lyaw_rad + lot_yaw)


class FailSafeMoraiUdpSender:
    """50 Hz fail-safe MORAI UDP 9093 sender with 0.45s heartbeat watchdog and clean brake/Park shutdown."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9093,
        max_speed_mps: float = 0.90,
        wire_max_steer_rad: float = math.radians(36.25),
    ) -> None:
        from morai_camera.parking_transport import parking_packet

        self._parking_packet = parking_packet
        self.addr = (host, int(port))
        self.max_speed_mps = float(np.clip(max_speed_mps, 0.20, 10.0 / 3.6))
        self.wire_max_steer_rad = float(wire_max_steer_rad)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._lock = threading.Lock()
        self._armed = False
        self._running = True
        self._speed_mps = 0.0
        self._steer_rad = 0.0
        self._wire_gear = 1
        self._stop = True
        self._deadline = 0.0
        self.packets_sent = 0
        self._last_error_log = -math.inf
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_wire_max_steer_rad(self, rad: float) -> None:
        with self._lock:
            self.wire_max_steer_rad = float(np.clip(rad, math.radians(25.0), math.radians(50.0)))

    def command(self, speed_mps: float, steer_rad: float, wire_gear: int, stop: bool) -> None:
        with self._lock:
            msteer = self.wire_max_steer_rad
            self._speed_mps = 0.0 if stop else float(np.clip(abs(speed_mps), 0.0, self.max_speed_mps))
            self._steer_rad = float(np.clip(steer_rad, -msteer, msteer))
            self._wire_gear = int(wire_gear) if int(wire_gear) in (1, 2, 3, 4) else 1
            if self._wire_gear in (1, 3):
                self._stop = True
                self._speed_mps = 0.0
            else:
                self._stop = bool(stop)
            self._deadline = time.monotonic() + 0.45
            self._armed = True

    def disarm_after_brake(self, wire_gear: int = 1, steer_rad: float = 0.0, hold_s: float = 0.35) -> None:
        self.command(0.0, steer_rad, wire_gear, True)
        time.sleep(max(0.05, hold_s))
        with self._lock:
            self._armed = False

    def _loop(self) -> None:
        while self._running:
            with self._lock:
                armed = self._armed
                now = time.monotonic()
                expired = now > self._deadline
                stop = self._stop or expired
                spd = 0.0 if stop else self._speed_mps
                msteer = self.wire_max_steer_rad
                st = float(np.clip(self._steer_rad, -msteer, msteer))
                gr = self._wire_gear
            if armed:
                try:
                    pkt = self._parking_packet(
                        spd,
                        st,
                        gr,
                        stop,
                        245,
                        max_steer=msteer,
                        speed_limit_mps=max(0.5, self.max_speed_mps),
                    )
                    self._sock.sendto(pkt, self.addr)
                    self.packets_sent += 1
                except (ValueError, OSError) as exc:
                    if now - self._last_error_log >= 1.0:
                        print(f"[v1.8 MORAI] UDP command failed: {exc}", flush=True)
                        self._last_error_log = now
                    if isinstance(exc, ValueError):
                        self.command(0., 0., gr, True)
            time.sleep(0.02)

    def close(self) -> None:
        try:
            self.disarm_after_brake(wire_gear=1, steer_rad=0.0, hold_s=0.25)
        except Exception:
            pass
        self._running = False
        self._thread.join(timeout=1.0)
        self._sock.close()


def simulate_pure_sac_2d(
    model: SAC,
    cfg: dict[str, Any],
    target_bay_id: str,
    start_state: VehicleState,
    extra_obstacles: tuple[ObstacleSpec, ...] = (),
    max_steps: int = 650,
    shared_env: ParkingV18Env | None = None,
) -> tuple[bool, str, list[tuple[float, float, float]]]:
    """Fast deterministic 2D preview of Pure SAC Model C from `start_state`."""
    env = shared_env if shared_env is not None else ParkingV18Env(
        cfg=cfg,
        safety_config=SafetyMonitorConfig(enabled=True, safety_margin_m=0.015, reaction_delay_s=0.04),
    )
    try:
        try:
            obs, _ = env.reset(
                seed=101,
                options={
                    "target_bay_id": target_bay_id,
                    "initial_state": start_state.copy(),
                    "extra_obstacles": extra_obstacles,
                },
            )
        except ValueError as exc:
            return False, f"invalid_start:{exc}", []
        path = [(start_state.x, start_state.y, start_state.theta)]
        info: dict[str, Any] = {}
        for _ in range(max_steps):
            act, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            s = env.sim.state
            path.append((s.x, s.y, s.theta))
            if term or trunc:
                break
        return bool(info.get("is_success", False)), str(info.get("outcome", "timeout")), path
    finally:
        if shared_env is None:
            env.close()


def plan_aisle_approach_if_needed(
    model: SAC,
    cfg: dict[str, Any],
    layout: ParkingLotLayout,
    vp: VehicleParams,
    target_bay_id: str,
    start_state: VehicleState,
    extra_obstacles: tuple[ObstacleSpec, ...],
    min_handoff_dist_m: float = 0.0,
) -> tuple[list[tuple[float, float, float]], VehicleState, list[tuple[float, float, float]]] | None:
    """Plan a smooth collision-free forward aisle path from a far lot position to an aisle handoff pose near `target_bay_id`."""
    bay = layout.get_bay(target_bay_id)
    scene = TargetBayCollisionScene(layout, target_bay_id, vp, extra_obstacles=extra_obstacles, epsilon_m=1e-6)
    bay_poly = shapely.Polygon(bay.vertices)
    # Free aisle region excluding all bays and buffered inward by 1.05m (vehicle half-width 0.91m + 0.14m margin)
    aisle_free = scene.map_allowed_region.difference(bay_poly)
    for ob in extra_obstacles:
        aisle_free = aisle_free.difference(shapely.Polygon(ob.vertices))
    aisle_eroded = aisle_free.buffer(-1.04)
    if aisle_eroded.is_empty:
        aisle_eroded = aisle_free.buffer(-0.94)
    if aisle_eroded.is_empty:
        return None

    gx, gy, gth = bay.goal_rear_axle_pose(vp)
    p0, p1 = bay.entrance_segment()
    ent_mid = 0.5 * (p0 + p1)
    out_dir = np.array([math.cos(gth), math.sin(gth)], dtype=np.float64)
    lat_dir = np.array([-math.sin(gth), math.cos(gth)], dtype=np.float64)

    # Candidate aisle handoff poses 3.2m..5.8m outside bay entrance
    candidates: list[VehicleState] = []
    yaw_offsets_deg = [0.0, 25.0, -25.0, 55.0, -55.0, 85.0, -85.0, 180.0]
    if bay.aisle_heading is not None:
        ah_rel = math.degrees(wrap_angle(float(bay.aisle_heading) - gth))
        yaw_offsets_deg = [ah_rel, wrap_angle(math.radians(ah_rel + 180.0)) * 180.0 / math.pi] + yaw_offsets_deg

    for dist_m in (2.0, 2.6, 1.5, 3.2, 3.8):
        for lat_m in (0.0, 1.2, -1.2, 2.0, -2.0):
            pt = ent_mid + dist_m * out_dir + lat_m * lat_dir
            if not shapely.covers(aisle_eroded, shapely.Point(float(pt[0]), float(pt[1]))):
                continue
            for yoff in yaw_offsets_deg:
                th = wrap_angle(gth + math.radians(yoff))
                cand = VehicleState(x=float(pt[0]), y=float(pt[1]), theta=th, v=0.0, delta=0.0, engaged_gear=1)
                cbody = shapely.Polygon(body_polygon(cand, vp))
                if not shapely.covers(aisle_free, cbody) or aisle_free.boundary.distance(cbody) < 0.08:
                    continue
                # The aisle follower only steers along the path, it cannot turn on the spot: a handoff
                # that needs a large heading change must be far enough away to drive that turn.
                d_c = math.hypot(cand.x - start_state.x, cand.y - start_state.y)
                dyaw_c = abs(wrap_angle(cand.theta - start_state.theta))
                if d_c < min_handoff_dist_m or (dyaw_c > math.radians(30.0) and d_c < HANDOFF_TURN_RADIUS_M * dyaw_c):
                    continue
                candidates.append(cand)

    # Sort candidates by Euclidean distance to current vehicle so approach is short & natural
    candidates.sort(key=lambda c: math.hypot(c.x - start_state.x, c.y - start_state.y))

    chosen_handoff: VehicleState | None = None
    chosen_sac_path: list[tuple[float, float, float]] = []
    shared_preview_env = ParkingV18Env(
        cfg=cfg,
        safety_config=SafetyMonitorConfig(enabled=True, safety_margin_m=0.015, reaction_delay_s=0.04),
    )
    try:
        for cand in candidates[:12]:
            # Fast (<0.05s) obstacle-free check on shared_env so 12 candidates finish in <0.4s
            ok, _, sac_path = simulate_pure_sac_2d(
                model,
                cfg,
                target_bay_id,
                cand,
                extra_obstacles=(),
                max_steps=320,
                shared_env=shared_preview_env,
            )
            if ok:
                chosen_handoff = cand
                chosen_sac_path = sac_path
                break
    finally:
        shared_preview_env.close()

    if chosen_handoff is None:
        return None

    # 2D 8-connected A* on 0.45m grid inside `aisle_eroded`
    res = 0.45
    minx, miny, maxx, maxy = aisle_free.bounds
    minx -= 2.0
    miny -= 2.0
    maxx += 2.0
    maxy += 2.0

    def to_cell(px: float, py: float) -> tuple[int, int]:
        return (int(round((px - minx) / res)), int(round((py - miny) / res)))

    def to_xy(ix: int, iy: int) -> tuple[float, float]:
        return (minx + ix * res, miny + iy * res)

    s_cell = to_cell(start_state.x, start_state.y)
    g_cell = to_cell(chosen_handoff.x, chosen_handoff.y)

    valid_cache: dict[tuple[int, int], bool] = {}

    def cell_ok(cell: tuple[int, int]) -> bool:
        if cell in (s_cell, g_cell):
            return True
        v = valid_cache.get(cell)
        if v is None:
            px, py = to_xy(*cell)
            v = bool(shapely.covers(aisle_eroded, shapely.Point(px, py)))
            valid_cache[cell] = v
        return v

    pq: list[tuple[float, float, tuple[int, int]]] = [(0.0, 0.0, s_cell)]
    came: dict[tuple[int, int], tuple[int, int]] = {}
    g_cost: dict[tuple[int, int], float] = {s_cell: 0.0}
    nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    found = False
    max_iters = 25_000
    it = 0
    while pq and it < max_iters:
        it += 1
        _, gc, cur = heapq.heappop(pq)
        if cur == g_cell:
            found = True
            break
        if gc > g_cost.get(cur, math.inf) + 1e-9:
            continue
        for dx, dy in nbrs:
            nxt = (cur[0] + dx, cur[1] + dy)
            if not cell_ok(nxt):
                continue
            ng = gc + math.hypot(dx, dy) * res
            if ng + 1e-9 < g_cost.get(nxt, math.inf):
                g_cost[nxt] = ng
                came[nxt] = cur
                hx, hy = to_xy(*nxt)
                h = math.hypot(hx - chosen_handoff.x, hy - chosen_handoff.y)
                heapq.heappush(pq, (ng + h, ng, nxt))

    if not found:
        return None

    cells = [g_cell]
    while cells[-1] != s_cell:
        cells.append(came[cells[-1]])
    cells.reverse()

    pts = np.array([to_xy(*c) for c in cells], dtype=np.float64)
    pts[0] = [start_state.x, start_state.y]
    pts[-1] = [chosen_handoff.x, chosen_handoff.y]
    # Moving-average smooth interior waypoints while keeping them inside `aisle_eroded`
    if len(pts) >= 5:
        for _ in range(4):
            new_pts = pts.copy()
            for i in range(1, len(pts) - 1):
                cand_pt = 0.25 * pts[i - 1] + 0.50 * pts[i] + 0.25 * pts[i + 1]
                if shapely.covers(aisle_eroded, shapely.Point(float(cand_pt[0]), float(cand_pt[1]))):
                    new_pts[i] = cand_pt
            pts = new_pts

    approach_poses: list[tuple[float, float, float]] = []
    for i in range(len(pts)):
        if i < len(pts) - 1:
            yaw_i = math.atan2(pts[i + 1, 1] - pts[i, 1], pts[i + 1, 0] - pts[i, 0])
        else:
            yaw_i = chosen_handoff.theta
        approach_poses.append((float(pts[i, 0]), float(pts[i, 1]), float(yaw_i)))

    # Align chosen_handoff heading with arrival tangent if Pure SAC also succeeds from arrival tangent!
    if len(approach_poses) >= 2:
        arr_yaw = approach_poses[-2][2]
        arr_cand = VehicleState(
            x=chosen_handoff.x,
            y=chosen_handoff.y,
            theta=arr_yaw,
            v=0.0,
            delta=0.0,
            engaged_gear=1,
        )
        arr_body = shapely.Polygon(body_polygon(arr_cand, vp))
        if shapely.covers(aisle_free, arr_body):
            ok_arr, _, sac_arr = simulate_pure_sac_2d(model, cfg, target_bay_id, arr_cand, extra_obstacles=(), max_steps=320)
            if ok_arr:
                chosen_handoff = arr_cand
                chosen_sac_path = sac_arr
                approach_poses[-1] = (arr_cand.x, arr_cand.y, arr_cand.theta)

    return approach_poses, chosen_handoff, chosen_sac_path


BAY_INTRUSION_M = 0.30
HANDOFF_TURN_RADIUS_M = 3.7  # MORAI minimum turning radius at full wire steer


def bay_intrusion_region(scene: TargetBayCollisionScene, target_bay_id: str):
    """Static floor for one live SAC mission. LiDAR is checked separately each tick."""
    if scene.target_bay_id != target_bay_id:
        raise ValueError("Parking bay and collision scene disagree")
    # Close sub-centimetre seams between painted bays before clipping the floor.
    floor = shapely.union_all([scene.drivable_region, scene.other_bays_union])
    floor = floor.buffer(0.005, join_style="mitre").buffer(-0.005, join_style="mitre")
    region = floor.intersection(scene.map_allowed_region.buffer(BAY_INTRUSION_M))
    region = region.difference(scene.forbidden_union)
    if scene.layout.obstacles:
        fixed = shapely.union_all([shapely.Polygon(o.vertices) for o in scene.layout.obstacles])
        region = region.difference(fixed)
    shapely.prepare(region)
    return region


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_MODEL_C)
    parser.add_argument("--target", type=str, default=None, help="Optional immediate target bay ID (e.g. angled_04). Otherwise wait for RViz 2D Goal Pose click.")
    parser.add_argument("--one-shot", action="store_true", help="Exit after completing `--target` instead of staying open for more RViz clicks.")
    parser.add_argument("--preview-only", action="store_true", help="Read live MORAI pose & show predicted trajectory in RViz without sending vehicle commands.")
    parser.add_argument("--pure-sac-only", action="store_true", help="Never use aisle approach even when starting 30m away across the parking lot.")
    parser.add_argument("--max-speed-mps", type=float, default=0.85, help="MORAI UDP velocity cap in m/s (default 0.85 m/s = 3.06 km/h for smooth MORAI velocity loop).")
    parser.add_argument("--log-dir", type=Path, default=None)
    parser.add_argument("--lap", action="store_true",
                        help="Search lap first (lot_lap.py: ring once, then into the middle aisle) at --lap-speed-mps; "
                             "/parking/lap_control PAUSE|RESUME; a bay picked on /parking/rl_goal ends the lap and parks; "
                             "exits after that one parking mission.")
    parser.add_argument("--udp-port", type=int, default=9093, help="MORAI command port (tests use another one).")
    parser.add_argument("--udp-lease", type=Path, default=Path("/tmp/morai_parking_udp_9093.lock"),
                        help="flock file that silences vehicle_command_bridge (tests use another one).")
    parser.add_argument("--lap-speed-mps", type=float, default=10.0 / 3.6,
                        help="Search lap speed cap (10 km/h, operator 2026-12-17; was 5 km/h). Corners still slow "
                             "to sqrt(0.8 m/s^2 / curvature) and the predictive emergency brake covers the higher speed.")
    parser.add_argument("--pose-shift-right-m", type=float, default=0.05,
                        help="Move the /vehicle/state pose this far to the vehicle's right before parking uses it "
                             "(operator 2026-12-17: every bay ended right of the paint). gnss_localizer antenna_y_m went "
                             "0.005 -> -0.045 on 2026-12-16 for highway driving, which puts the estimate 5 cm left of the "
                             "old one; 0.05 restores the old parking reference without touching driving. 0 = off.")
    args = parser.parse_args()

    import rclpy
    from geometry_msgs.msg import Point, PointStamped, PoseStamped
    from morai_common.occupancy import decode_occupancy
    from nav_msgs.msg import Path as PathMsg
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    from vehicle_state_interface_msgs.msg import CmdAndPoseVel, TrackedObstacles
    from visualization_msgs.msg import Marker, MarkerArray

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    cfg = load_v18_config()
    vp = VehicleParams.from_config(cfg)
    layout = ParkingLotLayout.load(cfg)
    lot_meta = json.loads(LOT_JSON_PATH.read_text(encoding="utf-8"))["meta"]
    world_origin = np.asarray(lot_meta["world_origin"], dtype=np.float64)
    world_yaw = float(lot_meta["world_yaw"])
    world_frame = str(lot_meta.get("world_frame", "mgeo_local"))

    print(f"[v1.8 MORAI] Loading Pure SAC checkpoint: {args.checkpoint.name} ...", flush=True)
    sac_model = SAC.load(str(args.checkpoint), device="cpu")
    print(
        f"[v1.8 MORAI] Loaded {args.checkpoint.name} (steps={sac_model.num_timesteps:,}, net={sac_model.policy_kwargs.get('net_arch')})",
        flush=True,
    )

    selectable_bays: dict[str, ParkingBay] = {
        b.id: b for b in layout.bays if b.is_selectable_rear_target
    }
    world_bay_polys: dict[str, shapely.Polygon] = {}
    for bid, b in selectable_bays.items():
        wpts = np.asarray(b.vertices, dtype=np.float64) @ _rotation_2d(world_yaw).T + world_origin
        world_bay_polys[bid] = shapely.Polygon(wpts)

    log_dir = args.log_dir or (
        Path(__file__).resolve().parents[1] / "reports" / f"v18_morai_live_{int(time.time())}"
    )
    log_dir.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = Node("parking_v18_sac_morai_node")

    latch_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    best_effort_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)

    pub_bays = node.create_publisher(MarkerArray, "/parking/rl_bays", latch_qos)
    pub_status = node.create_publisher(String, "/parking/rl_selection_status", latch_qos)
    pub_approach_path = node.create_publisher(PathMsg, "/parking/rl_path", latch_qos)
    pub_sac_path = node.create_publisher(PathMsg, "/parking/rl_ppo_prediction", latch_qos)

    data_lock = threading.Lock()
    latest_state: Any = None
    latest_state_rx = 0.0
    latest_tel: dict[str, Any] | None = None
    latest_tel_rx = 0.0
    latest_obs_msg: Any = None
    latest_obs_rx = 0.0

    mission_lock = threading.Lock()
    pending_target_id: list[str | None] = [args.target]
    active_target_id: list[str | None] = [None]
    cancel_current = threading.Event()
    shutdown_event = threading.Event()
    status_banner = ["WAIT_CLICK", "RViz 상단 '2D Goal Pose'로 하늘색 주차칸(17개) 내부를 클릭하세요."]

    def on_state(msg: Any) -> None:
        nonlocal latest_state, latest_state_rx
        with data_lock:
            latest_state = msg
            latest_state_rx = time.monotonic()

    def on_tel(msg: Any) -> None:
        nonlocal latest_tel, latest_tel_rx
        try:
            d = json.loads(msg.data)
        except Exception:
            return
        with data_lock:
            latest_tel = d
            latest_tel_rx = time.monotonic()

    def on_obs(msg: Any) -> None:
        nonlocal latest_obs_msg, latest_obs_rx
        with data_lock:
            latest_obs_msg = msg
            latest_obs_rx = time.monotonic()

    def set_banner(code: str, detail: str) -> None:
        status_banner[0] = code
        status_banner[1] = detail
        payload = {
            "status": code,
            "message": detail,
            "target_id": active_target_id[0],
            "preview_only": bool(args.preview_only),
            "checkpoint": args.checkpoint.name,
        }
        pub_status.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        (log_dir / "latest_status.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[v1.8 MORAI | {code}] {detail}", flush=True)
        publish_bay_markers()

    def publish_bay_markers() -> None:
        arr = MarkerArray()
        sel = active_target_id[0]
        for idx, b in enumerate(layout.bays):
            wpts = np.asarray(b.vertices, dtype=np.float64) @ _rotation_2d(world_yaw).T + world_origin
            poly = shapely.Polygon(wpts)
            m = Marker()
            m.header.frame_id = world_frame
            m.ns = "rl_parking_bays"
            m.id = idx
            m.type = Marker.LINE_STRIP
            m.pose.orientation.w = 1.0
            m.scale.x = 0.13
            m.color.a = 1.0
            if b.id == sel:
                m.color.r, m.color.g, m.color.b = 0.15, 1.0, 0.35
            elif b.id in selectable_bays:
                m.color.r, m.color.g, m.color.b = 0.0, 0.85, 1.0
            else:
                m.color.r, m.color.g, m.color.b = 0.55, 0.30, 0.30
                m.color.a = 0.45
            m.points = [Point(x=float(x), y=float(y), z=0.20) for x, y in poly.exterior.coords]
            arr.markers.append(m)

            if b.id in selectable_bays:
                txt = Marker()
                txt.header.frame_id = world_frame
                txt.ns = "rl_parking_labels"
                txt.id = idx
                txt.type = Marker.TEXT_VIEW_FACING
                txt.pose.orientation.w = 1.0
                txt.pose.position.x = float(poly.centroid.x)
                txt.pose.position.y = float(poly.centroid.y)
                txt.pose.position.z = 0.85
                txt.scale.z = 0.58
                txt.color = m.color
                txt.text = f"{b.id}{' [ACTIVE]' if b.id == sel else ''}"
                arr.markers.append(txt)

        st_m = Marker()
        st_m.header.frame_id = world_frame
        st_m.ns = "rl_parking_status"
        st_m.id = 0
        st_m.type = Marker.TEXT_VIEW_FACING
        st_m.pose.orientation.w = 1.0
        st_m.pose.position.x = float(world_origin[0])
        st_m.pose.position.y = float(world_origin[1]) + 13.0
        st_m.pose.position.z = 1.2
        st_m.scale.z = 0.72
        st_m.color.r = st_m.color.g = st_m.color.b = st_m.color.a = 1.0
        st_m.text = f"v1.8 Pure SAC (Model C 3.0M) | {status_banner[0]} | {sel or '대기 중'}\n{status_banner[1][:110]}"
        arr.markers.append(st_m)
        pub_bays.publish(arr)

    def publish_world_paths(
        approach_lot_poses: list[tuple[float, float, float]],
        sac_lot_poses: list[tuple[float, float, float]],
    ) -> None:
        stamp = node.get_clock().now().to_msg()
        for pub, poses in ((pub_approach_path, approach_lot_poses), (pub_sac_path, sac_lot_poses)):
            msg = PathMsg()
            msg.header.frame_id = world_frame
            msg.header.stamp = stamp
            for lx, ly, lth in poses:
                wx, wy, wth = lot_to_world(lx, ly, lth, world_origin, world_yaw)
                ps = PoseStamped()
                ps.header = msg.header
                ps.pose.position.x = wx
                ps.pose.position.y = wy
                ps.pose.position.z = 0.22
                ps.pose.orientation.z = math.sin(0.5 * wth)
                ps.pose.orientation.w = math.cos(0.5 * wth)
                msg.poses.append(ps)
            pub.publish(msg)

    def on_rviz_click(frame_id: str, wx: float, wy: float) -> None:
        if frame_id and frame_id != world_frame:
            set_banner("REJECTED", f"RViz Fixed Frame이 {world_frame}이어야 합니다 (현재: {frame_id})")
            return
        pt = shapely.Point(float(wx), float(wy))
        hit_id: str | None = None
        for bid, poly in world_bay_polys.items():
            if poly.covers(pt):
                hit_id = bid
                break
        if hit_id is None:
            set_banner("REJECTED", "하늘색 후진주차 가능 구역(17개 사선/직각 칸) 안쪽을 클릭해 주세요.")
            return
        with mission_lock:
            if active_target_id[0] is not None:
                cancel_current.set()
            pending_target_id[0] = hit_id

    node.create_subscription(CmdAndPoseVel, "/vehicle/state", on_state, best_effort_qos)
    node.create_subscription(String, "/vehicle/parking_telemetry", on_tel, best_effort_qos)
    node.create_subscription(TrackedObstacles, "/safety/current_obstacles", on_obs, best_effort_qos)
    node.create_subscription(PoseStamped, "/parking/rl_goal", lambda m: on_rviz_click(m.header.frame_id, m.pose.position.x, m.pose.position.y), 10)
    node.create_subscription(PointStamped, "/parking/rl_clicked_point", lambda m: on_rviz_click(m.header.frame_id, m.point.x, m.point.y), 10)
    node.create_timer(1.0, publish_bay_markers)
    lap_paused = threading.Event()

    def on_lap_control(msg: Any) -> None:
        cmd = msg.data.strip().upper()
        if cmd == "PAUSE":
            lap_paused.set()
        elif cmd == "RESUME":
            lap_paused.clear()
        print(f"[v1.8 MORAI] lap control: {cmd}", flush=True)

    node.create_subscription(String, "/parking/lap_control", on_lap_control, 10)

    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    def read_live_measurement() -> tuple[VehicleState, int, tuple[ObstacleSpec, ...], float, float]:
        """Return `(lot_vehicle_state, wire_gear, obstacle_specs, state_age_s, obs_age_s)` from real ROS 2 inputs."""
        now_mono = time.monotonic()
        now_ros = node.get_clock().now().nanoseconds / 1e9
        with data_lock:
            st_msg = latest_state
            st_rx = latest_state_rx
            tel = dict(latest_tel) if latest_tel is not None else None
            tel_rx = latest_tel_rx
            obs_msg = latest_obs_msg
            obs_rx = latest_obs_rx

        if st_msg is None or tel is None:
            raise RuntimeError("MORAI 차량 상태(/vehicle/state, /vehicle/parking_telemetry) 수신 대기 중")
        st_age = now_mono - st_rx
        tel_age = now_mono - tel_rx
        if st_age > 0.45 or tel_age > 0.45 or st_msg.status != 1:
            raise RuntimeError(f"MORAI 차량 상태 지연 (state_age={st_age:.2f}s, tel_age={tel_age:.2f}s)")

        p = st_msg.pose.position
        q = st_msg.pose.orientation
        wyaw_meas = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        # --pose-shift-right-m: vehicle-frame right is (sin yaw, -cos yaw).
        wx_park = float(p.x) + math.sin(wyaw_meas) * args.pose_shift_right_m
        wy_park = float(p.y) - math.cos(wyaw_meas) * args.pose_shift_right_m
        lx, ly, lth = world_to_lot(wx_park, wy_park, wyaw_meas, world_origin, world_yaw)
        spd_raw = float(st_msg.twist.linear.x)
        spd_mps = 0.0 if abs(spd_raw) <= 0.015 else spd_raw
        steer_rad = math.radians(float(tel.get("front_steer_angle_deg_raw", 0.0)))
        wire_gear = int(tel.get("gear", 1))
        engaged_gear = 1 if wire_gear == 4 else (-1 if wire_gear == 2 else 1)

        ego_st = VehicleState(
            x=lx,
            y=ly,
            theta=lth,
            v=spd_mps,
            delta=float(np.clip(steer_rad, -vp.max_steer_rad, vp.max_steer_rad)),
            engaged_gear=engaged_gear,
        )
        ego_poly_guard = shapely.Polygon(body_polygon(ego_st, vp)).buffer(0.06)

        obs_specs: list[ObstacleSpec] = []
        obs_age = math.inf
        if obs_msg is not None and (now_mono - obs_rx) <= 0.60:
            complete_scan = True
            try:
                decoded, _ = decode_occupancy(obs_msg, now_ros, world_frame, 1, max_age=0.60)
                for idx, obj in enumerate(decoded):
                    # Filter out flat <30cm ground/asphalt scan rings (real cars/cones/pillars are >=0.30m tall)
                    if float(obj["size"][2]) < 0.30:
                        continue
                    lpoly = (np.asarray(obj["polygon"], dtype=np.float64) - world_origin) @ _rotation_2d(world_yaw)
                    # Keep only nearby obstacles within 14m of ego so distant buildings don't slow raycasting
                    cxy = lpoly.mean(axis=0)
                    if math.hypot(float(cxy[0]) - lx, float(cxy[1]) - ly) > 14.0:
                        continue
                    sp = shapely.Polygon(lpoly)
                    if not sp.is_valid or sp.area < 0.05 or ego_poly_guard.intersects(sp):
                        complete_scan = False
                        continue
                    try:
                        obs_specs.append(ObstacleSpec(id=f"lidar_{obj['id']}_{idx}", kind="obstacle", vertices=lpoly))
                    except Exception:
                        complete_scan = False
                if complete_scan:
                    obs_age = max(0.0, now_mono - obs_rx)
            except Exception:
                obs_age = math.inf

        return ego_st, wire_gear, tuple(obs_specs), max(st_age, tel_age), obs_age

    # Acquire exclusive UDP 9093 sender if not preview-only, pausing any enabled vehicle_command_bridge safely
    udp_lease = None
    sender: FailSafeMoraiUdpSender | None = None
    wire_max_steer_calibrated = [False]

    if not args.preview_only:
        udp_lease = args.udp_lease.open("a+")
        fcntl.flock(udp_lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sender = FailSafeMoraiUdpSender(
            host="127.0.0.1",
            port=args.udp_port,
            max_speed_mps=max(args.max_speed_mps, args.lap_speed_mps) if args.lap else args.max_speed_mps,
            wire_max_steer_rad=math.radians(36.25),
        )

    def handle_sig(*_: Any) -> None:
        cancel_current.set()
        shutdown_event.set()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    publish_bay_markers()
    set_banner("READY", "MORAI 연결 대기 완료 — RViz '2D Goal Pose'로 하늘색 주차칸(17개)을 클릭하세요.")

    def calibrate_steer_scale_while_stopped(cur_wire_gear: int) -> None:
        """Measure exact MORAI full-scale steering angle (36.25 deg vs 45.0 deg) while braked at 0 m/s."""
        if sender is None or wire_max_steer_calibrated[0]:
            return
        # Send norm_steer = -0.20 (which corresponds to +0.20 * 36.25deg = 7.25deg if scale=36.25, or 9.0deg if scale=45.0)
        probe_rad = 0.20 * math.radians(36.25)
        hold_gear = cur_wire_gear if cur_wire_gear in (1, 2, 4) else 1
        t_end = time.monotonic() + 0.45
        while time.monotonic() < t_end and not shutdown_event.is_set():
            sender.command(0.0, probe_rad, hold_gear, True)
            time.sleep(0.03)
        try:
            ego_st, _, _, _, _ = read_live_measurement()
            meas_deg = abs(math.degrees(ego_st.delta))
            full_deg = meas_deg / 0.20 if meas_deg > 3.0 else 36.25
            if 41.0 <= full_deg <= 49.0:
                sender.set_wire_max_steer_rad(math.radians(45.0))
                print(f"[v1.8 MORAI] Auto-verified MORAI wire full-scale steering = 45.0 deg (measured {meas_deg:.2f} deg @ 20%)", flush=True)
            else:
                sender.set_wire_max_steer_rad(math.radians(36.25))
                print(f"[v1.8 MORAI] Auto-verified MORAI wire full-scale steering = 36.25 deg (measured {meas_deg:.2f} deg @ 20%)", flush=True)
            wire_max_steer_calibrated[0] = True
        except Exception:
            pass
        sender.command(0.0, 0.0, hold_gear, True)
        time.sleep(0.15)

    def shift_morai_gear_stopped(target_wire_gear: int, hold_steer_rad: float, timeout_s: float = 4.0) -> bool:
        """Brake to <= 0.05 m/s and wait until MORAI `/vehicle/parking_telemetry` acknowledges `target_wire_gear`."""
        assert sender is not None
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not cancel_current.is_set() and not shutdown_event.is_set():
            ego_st, cur_wg, _, _, _ = read_live_measurement()
            if cur_wg == target_wire_gear and abs(ego_st.v) <= 0.08:
                return True
            if abs(ego_st.v) > 0.05:
                # Brake in current gear first
                sender.command(0.0, hold_steer_rad, cur_wg if cur_wg in (1, 2, 4) else target_wire_gear, True)
            else:
                sender.command(0.0, hold_steer_rad, target_wire_gear, True)
            time.sleep(0.03)
        return False

    def execute_aisle_approach(
        target_bay_id: str,
        approach_poses: list[tuple[float, float, float]],
        handoff_pose: VehicleState,
    ) -> bool:
        """Follow smooth aisle path (D or R if waypoint starts behind car) to `handoff_pose` at low speed, then full stop."""
        assert sender is not None
        set_banner("AISLE_APPROACH", f"{target_bay_id}: 주차장 입구에서 목표칸 앞 통로로 이동 중 (파란 경로) ...")

        pts = np.array([[p[0], p[1]] for p in approach_poses], dtype=np.float64)
        safety_mon = PredictiveSafetyMonitor(
            vp,
            SafetyMonitorConfig(enabled=True, safety_margin_m=0.02, reaction_delay_s=0.05,
                                recover_when_on_boundary=True),
        )
        active_wg = 0
        fwd_blocked_since: float | None = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < 85.0 and not cancel_current.is_set() and not shutdown_event.is_set():
            ego_st, cur_wg, obs_specs, fb_age, ob_age = read_live_measurement()
            dist_goal = math.hypot(ego_st.x - handoff_pose.x, ego_st.y - handoff_pose.y)
            if dist_goal <= 0.45:
                t_stop = time.monotonic() + 2.5
                while time.monotonic() < t_stop and not shutdown_event.is_set():
                    est_s, wg_s, _, _, _ = read_live_measurement()
                    sender.command(0.0, est_s.delta, wg_s if wg_s in (2, 4) else 4, True)
                    if abs(est_s.v) <= 0.04:
                        return True
                    time.sleep(0.03)
                return True

            dists = np.hypot(pts[:, 0] - ego_st.x, pts[:, 1] - ego_st.y)
            near_idx = int(np.argmin(dists))
            look_m = 2.00
            lh_pt = pts[-1]
            for j in range(near_idx, len(pts)):
                if math.hypot(pts[j, 0] - ego_st.x, pts[j, 1] - ego_st.y) >= look_m:
                    lh_pt = pts[j]
                    break

            dx = float(lh_pt[0] - ego_st.x)
            dy = float(lh_pt[1] - ego_st.y)
            c, s = math.cos(ego_st.theta), math.sin(ego_st.theta)
            lx_v = dx * c + dy * s
            ly_v = -dx * s + dy * c
            ld = max(0.85, math.hypot(lx_v, ly_v))

            # Use reverse (R=2) if target lookahead is cleanly behind the vehicle so we don't force a wide U-turn in a narrow lane
            if active_wg == 0:
                want_wg = 2 if lx_v < -0.25 else 4
            elif active_wg == 2:
                want_wg = 4 if lx_v > 0.35 else 2
            else:
                want_wg = 2 if lx_v < -0.55 else 4

            if cur_wg != want_wg:
                if not shift_morai_gear_stopped(want_wg, 0.0):
                    set_banner("FAULT", "통로 이동 기어 체결 시간초과")
                    return False
                active_wg = want_wg
                continue
            active_wg = want_wg

            if want_wg == 4:
                if lx_v <= 0.05:
                    steer_cmd = math.copysign(sender.wire_max_steer_rad, ly_v if abs(ly_v) > 1e-3 else 1.0)
                else:
                    steer_cmd = math.atan2(2.0 * vp.wheelbase_m * ly_v, ld * ld)
            else:
                if lx_v >= -0.05:
                    steer_cmd = -math.copysign(sender.wire_max_steer_rad, ly_v if abs(ly_v) > 1e-3 else 1.0)
                else:
                    steer_cmd = math.atan2(-2.0 * vp.wheelbase_m * ly_v, ld * ld)

            steer_cmd = float(np.clip(steer_cmd, -sender.wire_max_steer_rad, sender.wire_max_steer_rad))
            spd_cmd = float(np.clip(0.30 + 0.35 * dist_goal, 0.32, min(0.80, args.max_speed_mps)))
            if abs(steer_cmd) > 0.35:
                spd_cmd = min(spd_cmd, 0.52)

            bay = layout.get_bay(target_bay_id)
            gx, gy, gth = bay.goal_rear_axle_pose(vp)
            now_t = time.monotonic() - t0
            est = OperationalEstimate(
                x=ego_st.x,
                y=ego_st.y,
                theta=ego_st.theta,
                v=ego_st.v,
                delta=ego_st.delta,
                goal_x=gx,
                goal_y=gy,
                goal_theta=gth,
                target_bay_vertices=bay.vertices.copy(),
                target_tracking_valid=True,
                pos_uncertainty_xy_m=(0.01, 0.01),
                heading_uncertainty_rad=math.radians(0.3),
                uncertainty_valid=True,
                uncertainty_within_bounds=True,
                current_time_s=now_t,
                last_target_obs_timestamp_s=now_t,
                obstacle_loc_timestamp_s=max(0.0, now_t - ob_age),
                control_feedback_timestamp_s=max(0.0, now_t - fb_age),
                perceived_obstacle_polygons=tuple(o.vertices for o in obs_specs),
            )
            scene_now = TargetBayCollisionScene(layout, target_bay_id, vp, extra_obstacles=obs_specs, epsilon_m=1e-6)
            signed_req_spd = spd_cmd if want_wg == 4 else -spd_cmd
            eg_now = 1 if want_wg == 4 else -1
            ebrake = safety_mon.should_emergency_brake(est, signed_req_spd, steer_cmd, eg_now, scene_now.map_allowed_region)
            if ebrake:
                sender.command(0.0, steer_cmd, want_wg, True)
            else:
                sender.command(spd_cmd, steer_cmd, want_wg, False)
            # Nose stuck against a bay/boundary: every forward move is braked. Back out (the same
            # monitor checks every reverse tick), swinging the nose toward the path, then re-plan.
            if ebrake and want_wg == 4 and abs(ego_st.v) <= 0.05:
                if fwd_blocked_since is None:
                    fwd_blocked_since = time.monotonic()
                elif time.monotonic() - fwd_blocked_since > 2.0:
                    # Pick the reverse steer the monitor lets back out furthest (dry run on the map and the
                    # current obstacles, up to 1.6 m); on a tie prefer the one swinging the nose toward the path.
                    pref = -math.copysign(1.0, ly_v if abs(ly_v) > 1e-3 else 1.0)
                    best_free, esc_steer = -1.0, pref * sender.wire_max_steer_rad
                    for frac in (1.0, 0.5, 0.0, -0.5, -1.0):
                        cand_steer = pref * frac * sender.wire_max_steer_rad
                        sim = VehicleState(x=ego_st.x, y=ego_st.y, theta=ego_st.theta, v=0.0, delta=cand_steer, engaged_gear=-1)
                        free_m = 0.0
                        while free_m < 1.6:
                            est_d = OperationalEstimate(
                                x=sim.x, y=sim.y, theta=sim.theta, v=-0.4, delta=cand_steer,
                                goal_x=gx, goal_y=gy, goal_theta=gth, target_bay_vertices=bay.vertices.copy(),
                                target_tracking_valid=True, pos_uncertainty_xy_m=(0.01, 0.01),
                                heading_uncertainty_rad=math.radians(0.3), uncertainty_valid=True,
                                uncertainty_within_bounds=True, current_time_s=1.0, last_target_obs_timestamp_s=1.0,
                                obstacle_loc_timestamp_s=1.0, control_feedback_timestamp_s=1.0,
                                perceived_obstacle_polygons=tuple(o.vertices for o in obs_specs),
                            )
                            if safety_mon.should_emergency_brake(est_d, -0.4, cand_steer, -1, scene_now.map_allowed_region):
                                break
                            sim.x -= 0.1 * math.cos(sim.theta)
                            sim.y -= 0.1 * math.sin(sim.theta)
                            sim.theta = wrap_angle(sim.theta - 0.1 / vp.wheelbase_m * math.tan(cand_steer))
                            free_m += 0.1
                        if free_m > best_free + 0.15:
                            best_free, esc_steer = free_m, cand_steer
                    if best_free < 0.3:
                        set_banner("SAFE_STOP", f"{target_bay_id}: 앞뒤 모두 막힘 - 정지")
                        return False
                    if not shift_morai_gear_stopped(2, esc_steer):
                        set_banner("FAULT", "통로 이동 기어 체결 시간초과")
                        return False
                    set_banner("AISLE_APPROACH", f"{target_bay_id}: 앞이 막힘 - 후진으로 빠져나와 다시 계획 ...")
                    t_settle = time.monotonic() + 2.0  # let the wheels reach the chosen steer before moving
                    while time.monotonic() < t_settle and not shutdown_event.is_set():
                        e1, _, _, _, _ = read_live_measurement()
                        if abs(e1.delta - esc_steer) < math.radians(3.0):
                            break
                        sender.command(0.0, esc_steer, 2, True)
                        time.sleep(0.03)
                    x0, y0 = ego_st.x, ego_st.y
                    t_esc = time.monotonic() + 8.0
                    while time.monotonic() < t_esc and not cancel_current.is_set() and not shutdown_event.is_set():
                        e2, _, ob2, fb2, oa2 = read_live_measurement()
                        if math.hypot(e2.x - x0, e2.y - y0) >= 1.6:
                            break
                        now2 = time.monotonic() - t0
                        est2 = OperationalEstimate(
                            x=e2.x, y=e2.y, theta=e2.theta, v=e2.v, delta=e2.delta,
                            goal_x=gx, goal_y=gy, goal_theta=gth, target_bay_vertices=bay.vertices.copy(),
                            target_tracking_valid=True, pos_uncertainty_xy_m=(0.01, 0.01),
                            heading_uncertainty_rad=math.radians(0.3), uncertainty_valid=True,
                            uncertainty_within_bounds=True, current_time_s=now2, last_target_obs_timestamp_s=now2,
                            obstacle_loc_timestamp_s=max(0.0, now2 - oa2),
                            control_feedback_timestamp_s=max(0.0, now2 - fb2),
                            perceived_obstacle_polygons=tuple(o.vertices for o in ob2),
                        )
                        sc2 = TargetBayCollisionScene(layout, target_bay_id, vp, extra_obstacles=ob2, epsilon_m=1e-6)
                        if safety_mon.should_emergency_brake(est2, -0.4, esc_steer, -1, sc2.map_allowed_region):
                            break
                        sender.command(0.4, esc_steer, 2, False)
                        time.sleep(0.03)
                    t_stop = time.monotonic() + 2.5
                    while time.monotonic() < t_stop and not shutdown_event.is_set():
                        e3, _, _, _, _ = read_live_measurement()
                        sender.command(0.0, esc_steer, 2, True)
                        if abs(e3.v) <= 0.04:
                            break
                        time.sleep(0.03)
                    return "REPLAN"
            else:
                fwd_blocked_since = None
            time.sleep(0.03)
        return False

    def execute_pure_sac_parking(target_bay_id: str) -> None:
        """Run closed-loop v1.8 `MoraiOperationalParkingRuntime` (`Model C 3.0M`) in MORAI."""
        assert sender is not None
        ego_st0, cur_wg0, obs_specs0, _, _ = read_live_measurement()
        bay = layout.get_bay(target_bay_id)
        gx, gy, gth = bay.goal_rear_axle_pose(vp)

        runtime = MoraiOperationalParkingRuntime(
            policy_predict_fn=lambda obs_vec, det: sac_model.predict(obs_vec, deterministic=det)[0],
            cfg=cfg,
            layout=layout,
            safety_cfg=SafetyMonitorConfig(enabled=True, safety_margin_m=0.015, reaction_delay_s=0.04,
                                           recover_when_on_boundary=True),
        )
        init_engaged = 1 if cur_wg0 == 4 else (-1 if cur_wg0 == 2 else 1)
        ego_st0.v = 0.0
        ego_st0.engaged_gear = init_engaged
        runtime.reset_mission(target_bay_id, initial_state=ego_st0, initial_engaged_gear=init_engaged)

        # Peek first policy action to engage exact requested starting gear (D=4 or R=2) if currently in P(1)
        est0 = OperationalEstimate(
            x=ego_st0.x,
            y=ego_st0.y,
            theta=ego_st0.theta,
            v=0.0,
            delta=ego_st0.delta,
            goal_x=gx,
            goal_y=gy,
            goal_theta=gth,
            target_bay_vertices=bay.vertices.copy(),
            target_tracking_valid=True,
            pos_uncertainty_xy_m=(0.01, 0.01),
            heading_uncertainty_rad=math.radians(0.3),
            uncertainty_valid=True,
            uncertainty_within_bounds=True,
            current_time_s=0.0,
            last_target_obs_timestamp_s=0.0,
            obstacle_loc_timestamp_s=0.0,
            control_feedback_timestamp_s=0.0,
            perceived_obstacle_polygons=tuple(o.vertices for o in obs_specs0),
        )
        first_av, _ = runtime.step_policy_10hz(est0, init_engaged)
        desired_init_wg = 2 if first_av < -0.05 else 4
        desired_init_eg = -1 if desired_init_wg == 2 else 1

        if cur_wg0 != desired_init_wg:
            set_banner("SHIFTING_INIT", f"{target_bay_id}: 초기 기어({'R' if desired_init_wg == 2 else 'D'}) 체결 중 ...")
            if not shift_morai_gear_stopped(desired_init_wg, ego_st0.delta):
                set_banner("FAULT", "초기 기어 체결 실패 (정지 후 다시 시도해 주세요)")
                return
            ego_st0, cur_wg0, obs_specs0, _, _ = read_live_measurement()
            ego_st0.v = 0.0
            ego_st0.engaged_gear = desired_init_eg
            runtime.reset_mission(target_bay_id, initial_state=ego_st0, initial_engaged_gear=desired_init_eg)

        set_banner("PURE_SAC_ACTIVE", f"{target_bay_id}: 순수 강화학습({sac_model.num_timesteps:,} 스텝) 실시간 후진주차 중 (보라색 경로) ...")

        monitor_region = bay_intrusion_region(runtime.scene, target_bay_id)
        trace_file = (log_dir / f"sac_trial_{target_bay_id}_{int(time.time())}.jsonl").open("w", encoding="utf-8")
        t_mission0 = time.monotonic()
        next_policy_t = t_mission0
        last_ctrl_t = t_mission0
        latched_eg = 1 if cur_wg0 == 4 else -1

        try:
            while not cancel_current.is_set() and not shutdown_event.is_set():
                now_m = time.monotonic()
                ego_st, cur_wg, obs_specs, fb_age, ob_age = read_live_measurement()
                if cur_wg in (2, 4) and abs(ego_st.v) > 0.08:
                    latched_eg = 1 if cur_wg == 4 else -1
                ego_st.engaged_gear = latched_eg

                # Refresh dynamic collision scene with latest LiDAR obstacles
                runtime.scene = TargetBayCollisionScene(
                    layout,
                    target_bay_id,
                    vp,
                    extra_obstacles=obs_specs,
                    epsilon_m=1e-6,
                )
                runtime.scene.safety_allowed_region = monitor_region if math.isfinite(ob_age) else None

                cur_t = runtime.controller.elapsed_time_s
                est = OperationalEstimate(
                    x=ego_st.x,
                    y=ego_st.y,
                    theta=ego_st.theta,
                    v=ego_st.v,
                    delta=ego_st.delta,
                    goal_x=gx,
                    goal_y=gy,
                    goal_theta=gth,
                    target_bay_vertices=bay.vertices.copy(),
                    target_tracking_valid=True,
                    pos_uncertainty_xy_m=(0.01, 0.01),
                    heading_uncertainty_rad=math.radians(0.3),
                    uncertainty_valid=True,
                    uncertainty_within_bounds=True,
                    current_time_s=cur_t,
                    last_target_obs_timestamp_s=cur_t,
                    obstacle_loc_timestamp_s=max(0.0, cur_t - ob_age),
                    control_feedback_timestamp_s=max(0.0, cur_t - fb_age),
                    perceived_obstacle_polygons=tuple(o.vertices for o in obs_specs),
                )

                if now_m >= next_policy_t:
                    runtime.step_policy_10hz(est, latched_eg)
                    next_policy_t = now_m + 0.10

                # Advance 100 Hz GearFSM / SafetyMonitor substeps matching real elapsed wall-clock dt
                dt_wall = min(0.05, max(0.01, now_m - last_ctrl_t))
                last_ctrl_t = now_m
                n_sub = max(1, int(round(dt_wall / 0.01)))
                work_st = ego_st.copy()
                wire_cmd = None
                for _ in range(n_sub):
                    wire_cmd = runtime.step_control_100hz(est, work_st, mutate_state_in_place=True)
                latched_eg = work_st.engaged_gear

                assert wire_cmd is not None
                tgt_spd_mag = abs(runtime.controller.last_applied_command[0])
                tgt_steer_rad = float(
                    np.clip(
                        runtime.controller.last_applied_command[1],
                        -sender.wire_max_steer_rad,
                        sender.wire_max_steer_rad,
                    )
                )
                req_wg = wire_cmd.wire_gear

                # Enforce real MORAI stopped gear acknowledgement on D <-> R transitions
                if req_wg in (2, 4) and cur_wg != req_wg:
                    if abs(ego_st.v) > 0.05:
                        sender.command(0.0, tgt_steer_rad, cur_wg if cur_wg in (2, 4) else req_wg, True)
                    else:
                        sender.command(0.0, tgt_steer_rad, req_wg, True)
                elif wire_cmd.operational_status != "ACTIVE" or wire_cmd.safety_intervened or tgt_spd_mag <= 0.02:
                    hold_wg = 1 if (wire_cmd.operational_status == "COMPLETED_REPORTED" and abs(ego_st.v) <= 0.05) else (cur_wg if cur_wg in (2, 4) else 2)
                    sender.command(0.0, tgt_steer_rad, hold_wg, True)
                else:
                    sender.command(min(tgt_spd_mag, args.max_speed_mps), tgt_steer_rad, req_wg, False)

                pos_err_cm = math.hypot(ego_st.x - gx, ego_st.y - gy) * 100.0
                hdg_err_deg = abs(math.degrees(wrap_angle(ego_st.theta - gth)))
                trace_file.write(
                    json.dumps(
                        {
                            "t_s": round(now_m - t_mission0, 3),
                            "x": round(ego_st.x, 4),
                            "y": round(ego_st.y, 4),
                            "theta_deg": round(math.degrees(ego_st.theta), 2),
                            "v_mps": round(ego_st.v, 4),
                            "delta_deg": round(math.degrees(ego_st.delta), 2),
                            "wire_gear": cur_wg,
                            "req_wire_gear": req_wg,
                            "tgt_spd_mps": round(tgt_spd_mag, 4),
                            "status": wire_cmd.operational_status,
                            "safety": wire_cmd.safety_intervened,
                            "bay_intrusion_enabled": math.isfinite(ob_age),
                            "pos_err_cm": round(pos_err_cm, 2),
                            "hdg_err_deg": round(hdg_err_deg, 2),
                        }
                    )
                    + "\n"
                )

                if wire_cmd.operational_status == "COMPLETED_REPORTED":
                    shift_morai_gear_stopped(1, 0.0, timeout_s=3.0)
                    sender.disarm_after_brake(wire_gear=1, steer_rad=0.0, hold_s=0.4)
                    set_banner(
                        "PARKED_SUCCESS",
                        f"{target_bay_id} 주차 완료! (P 기어 체결 | 위치 오차 {pos_err_cm:.1f} cm, 각도 오차 {hdg_err_deg:.2f} deg)",
                    )
                    return

                if wire_cmd.operational_status in ("TIMEOUT_SAFE_STOP", "HOLD_FAILED_SAFE_STOP"):
                    shift_morai_gear_stopped(1, ego_st.delta, timeout_s=2.5)
                    sender.disarm_after_brake(wire_gear=1, steer_rad=ego_st.delta, hold_s=0.3)
                    set_banner(
                        "SAFE_STOP",
                        f"{target_bay_id} 안전 정지 종료 ({wire_cmd.operational_status} | 현재 오차 {pos_err_cm:.1f} cm)",
                    )
                    return

                time.sleep(0.02)
        finally:
            trace_file.close()
            if cancel_current.is_set() and sender is not None:
                sender.disarm_after_brake(wire_gear=1, steer_rad=0.0, hold_s=0.25)

    def execute_search_lap() -> None:
        """Drive the search lap (D gear, low speed, predictive emergency braking) until done, a bay is picked or shutdown.

        PAUSE (from the parking supervisor when a free bay is seen) brakes to a stop and holds; RESUME goes on.
        Stale state/obstacle input or a predicted collision / map-boundary violation brakes.
        """
        import lot_lap

        assert sender is not None
        path_w, middle_at = lot_lap.build_lap_path()
        if lot_lap.load_user_points() is not None:
            # path drawn in the parking GUI: drive it only if it still passes the GUI's save check
            problems = lot_lap.check_path(path_w)
            if problems:
                print(f"[v1.8 MORAI] user lap path rejected ({len(problems)} problem points): built-in lap used", flush=True)
                path_w, middle_at = lot_lap.build_lap_path(use_user=False)
            else:
                print(f"[v1.8 MORAI] user lap path from {lot_lap.USER_PATH.name} ({len(path_w) * 0.25:.0f} m)", flush=True)
        path_l = (path_w - world_origin) @ _rotation_2d(world_yaw)
        fol = lot_lap.LapFollower(path_l, vp.wheelbase_m, sender.wire_max_steer_rad, speed_mps=args.lap_speed_mps)
        safety_mon = PredictiveSafetyMonitor(
            vp, SafetyMonitorConfig(enabled=True, safety_margin_m=0.02, reaction_delay_s=0.05, recover_when_on_boundary=True))
        lap_bay = next(iter(selectable_bays))
        ego0, _, _, _, _ = read_live_measurement()
        # join where the road stack stopped: entrance link 041_0 or the east aisle (link 750) next to the
        # angled bays; the first 40 m never reach the second pass of the ring
        fol.i = int(np.argmin(np.hypot(path_l[:160, 0] - ego0.x, path_l[:160, 1] - ego0.y)))
        set_banner("LAP_RUNNING", f"주차장 탐색 주행 시작 ({fol.length:.0f} m, 최고 {args.lap_speed_mps * 3.6:.0f} km/h)")
        t0 = time.monotonic(); state = "LAP_RUNNING"; blocked_since = None; last_report = 0.
        while not shutdown_event.is_set():
            if pending_target_id[0] is not None:
                break
            try:
                ego_st, cur_wg, obs_specs, fb_age, ob_age = read_live_measurement()
            except Exception as exc:
                sender.command(0.0, 0.0, 4, True)
                if state != "LAP_WAIT_INPUT":
                    state = "LAP_WAIT_INPUT"; set_banner(state, f"입력 대기로 정지: {exc}")
                time.sleep(0.05)
                continue
            if fol.done:
                break
            if lap_paused.is_set():
                sender.command(0.0, ego_st.delta, cur_wg if cur_wg in (2, 4) else 4, True)
                if state != "LAP_PAUSED":
                    state = "LAP_PAUSED"; set_banner(state, "빈 칸 확인을 위해 정지")
                time.sleep(0.03)
                continue
            if cur_wg != 4:
                if not shift_morai_gear_stopped(4, 0.0):
                    set_banner("FAULT", "탐색 주행 D 기어 체결 시간초과")
                    return
                continue
            spd, steer = fol.command(ego_st.x, ego_st.y, ego_st.theta, ego_st.v)
            if ob_age > 0.6:
                ebrake, why = True, "장애물 입력 지연"
            else:
                now_t = time.monotonic() - t0
                bay = layout.get_bay(lap_bay)
                est = OperationalEstimate(
                    x=ego_st.x, y=ego_st.y, theta=ego_st.theta, v=ego_st.v, delta=ego_st.delta,
                    goal_x=0.0, goal_y=0.0, goal_theta=0.0, target_bay_vertices=bay.vertices.copy(),
                    target_tracking_valid=True, pos_uncertainty_xy_m=(0.01, 0.01),
                    heading_uncertainty_rad=math.radians(0.3), uncertainty_valid=True, uncertainty_within_bounds=True,
                    current_time_s=now_t, last_target_obs_timestamp_s=now_t,
                    obstacle_loc_timestamp_s=max(0.0, now_t - ob_age), control_feedback_timestamp_s=max(0.0, now_t - fb_age),
                    perceived_obstacle_polygons=tuple(o.vertices for o in obs_specs))
                scene_now = TargetBayCollisionScene(layout, lap_bay, vp, extra_obstacles=obs_specs, epsilon_m=1e-6)
                ebrake = safety_mon.should_emergency_brake(est, spd, steer, 1, scene_now.map_allowed_region)
                why = "충돌/경계 예측"
            if ebrake:
                sender.command(0.0, steer, 4, True)
                blocked_since = blocked_since or time.monotonic()
                if state != "LAP_BLOCKED" and time.monotonic() - blocked_since > 1.0:
                    state = "LAP_BLOCKED"; set_banner(state, f"탐색 주행 안전 정지: {why}")
            else:
                blocked_since = None
                sender.command(spd, steer, 4, False)
                if state != "LAP_RUNNING":
                    state = "LAP_RUNNING"; set_banner(state, "탐색 주행 재개")
            if time.monotonic() - last_report > 2.0:
                last_report = time.monotonic()
                part = "가운데 통로" if fol.i >= middle_at else "순환로"
                print(f"[v1.8 MORAI] lap {fol.i * 0.25:.0f}/{fol.length:.0f} m ({part}) v={ego_st.v:.2f}", flush=True)
            time.sleep(0.03)
        # come to a full stop so a picked bay can start (the mission loop rejects a moving car)
        t_stop = time.monotonic() + 4.0
        while time.monotonic() < t_stop and not shutdown_event.is_set():
            try:
                ego_st, cur_wg, _, _, _ = read_live_measurement()
            except Exception:
                break
            sender.command(0.0, ego_st.delta, cur_wg if cur_wg in (2, 4) else 4, True)
            if abs(ego_st.v) <= 0.04:
                break
            time.sleep(0.03)
        if fol.done:
            set_banner("LAP_DONE", "주차장 탐색 주행 완료: 빈 칸 선택 대기")

    if args.lap and sender is not None:
        try:
            t_wait = time.monotonic() + 4.0
            while True:   # first fresh measurement, as for a parking target
                try:
                    _, cur_wg, _, _, _ = read_live_measurement(); break
                except Exception:
                    if time.monotonic() >= t_wait: raise
                    time.sleep(0.05)
            calibrate_steer_scale_while_stopped(cur_wg)
            execute_search_lap()
        except Exception as exc:
            sender.disarm_after_brake(wire_gear=1, steer_rad=0.0, hold_s=0.3)
            set_banner("ERROR", f"탐색 주행 오류: {exc}")

    try:
        while not shutdown_event.is_set():
            target_id: str | None = None
            with mission_lock:
                if pending_target_id[0] is not None:
                    target_id = pending_target_id[0]
                    pending_target_id[0] = None
                    active_target_id[0] = target_id
                    cancel_current.clear()

            if target_id is None:
                time.sleep(0.05)
                continue

            if target_id not in selectable_bays:
                set_banner("REJECTED", f"지원되지 않는 목표 주차칸: {target_id}")
                active_target_id[0] = None
                continue

            try:
                # Wait up to 4s for initial fresh ROS 2 measurement
                t_wait = time.monotonic() + 4.0
                while True:
                    try:
                        ego_st, cur_wg, obs_specs, _, _ = read_live_measurement()
                        break
                    except Exception as exc:
                        if time.monotonic() >= t_wait:
                            raise exc
                        time.sleep(0.05)

                if abs(ego_st.v) > 0.08:
                    set_banner("REJECTED", "차량이 이동 중입니다. 정차 상태에서 주차칸을 선택해 주세요.")
                    active_target_id[0] = None
                    continue

                set_banner("CHECKING_2D", f"{target_id}: 경로 확인 및 즉시 출발 준비 중 ...")
                bay_obj = layout.get_bay(target_id)
                gx_b, gy_b, _ = bay_obj.goal_rear_axle_pose(vp)
                goal_dist = math.hypot(ego_st.x - gx_b, ego_st.y - gy_b)

                # Test direct Pure SAC first if within 7.2m of goal (takes <0.10s with extra_obstacles=())
                if goal_dist <= 7.2 or args.pure_sac_only:
                    direct_ok, direct_outcome, sac_preview_path = simulate_pure_sac_2d(
                        sac_model, cfg, target_id, ego_st, extra_obstacles=(), max_steps=300
                    )
                else:
                    direct_ok, direct_outcome, sac_preview_path = False, "far_from_bay_aisle", []

                approach_poses: list[tuple[float, float, float]] = []
                handoff_state: VehicleState | None = None

                if direct_ok or args.pure_sac_only:
                    publish_world_paths([], sac_preview_path)
                else:
                    planned = plan_aisle_approach_if_needed(
                        sac_model,
                        cfg,
                        layout,
                        vp,
                        target_id,
                        ego_st,
                        obs_specs,
                    )
                    if planned is not None:
                        approach_poses, handoff_state, sac_preview_path = planned
                        publish_world_paths(approach_poses, sac_preview_path)
                    else:
                        publish_world_paths([], sac_preview_path)

                if args.preview_only:
                    mode_txt = "직접 Pure SAC 성공 예상" if direct_ok else (
                        "통로 접근(파랑) 후 Pure SAC(보라) 성공 예상" if handoff_state is not None else f"현재 자세 단독 예상: {direct_outcome}"
                    )
                    set_banner("PREVIEW_ONLY", f"{target_id}: {mode_txt} (미리보기 모드 — 명령 미전송)")
                    active_target_id[0] = None
                    continue

                calibrate_steer_scale_while_stopped(cur_wg)

                if not direct_ok and not args.pure_sac_only:
                    # The learned policy only starts from a pose its 2D preview accepts. Drive the aisle
                    # approach (re-planned from where the car stopped, at most 3 tries) until it does.
                    sac_ready = False
                    app_failed = False
                    if handoff_state is None or len(approach_poses) < 2:
                        handoff_state = None
                        # No approach from here (e.g. stopped across the bay, right in front of it). SAC may
                        # already start here (only the 7.2 m pre-check said no); otherwise drive straight
                        # ahead or back first to a pose that has an approach (or where SAC starts).
                        scene_rp = TargetBayCollisionScene(layout, target_id, vp, extra_obstacles=obs_specs, epsilon_m=1e-6)
                        for shift_m in (0.0, 3.0, -3.0, 5.0, -5.0, 7.0):
                            vst = VehicleState(x=ego_st.x + shift_m * math.cos(ego_st.theta),
                                               y=ego_st.y + shift_m * math.sin(ego_st.theta),
                                               theta=ego_st.theta, v=0.0, delta=0.0, engaged_gear=1)
                            sweep = shapely.union_all([shapely.Polygon(body_polygon(VehicleState(
                                x=ego_st.x + f * shift_m * math.cos(ego_st.theta), y=ego_st.y + f * shift_m * math.sin(ego_st.theta),
                                theta=ego_st.theta, v=0.0, delta=0.0, engaged_gear=1), vp)) for f in np.linspace(0.0, 1.0, 7)])
                            if shift_m != 0.0 and not shapely.covers(scene_rp.map_allowed_region, sweep):
                                continue
                            v_ok, _, v_preview = simulate_pure_sac_2d(sac_model, cfg, target_id, vst, extra_obstacles=(), max_steps=400)
                            if shift_m == 0.0:
                                if v_ok:
                                    sac_ready = True
                                    publish_world_paths([], v_preview)
                                    break
                                continue
                            v_plan = None if v_ok else plan_aisle_approach_if_needed(
                                sac_model, cfg, layout, vp, target_id, vst, obs_specs)
                            if v_ok or v_plan is not None:
                                print(f"[v1.8 MORAI] no approach from the stop pose: straight {shift_m:+.0f} m first", flush=True)
                                approach_poses = [(ego_st.x, ego_st.y, ego_st.theta), (vst.x, vst.y, vst.theta)]
                                handoff_state = vst
                                publish_world_paths(approach_poses, [])
                                break
                    for app_try in range(0 if sac_ready else 4):
                        if handoff_state is None or len(approach_poses) < 2:
                            break
                        ok_app = execute_aisle_approach(target_id, approach_poses, handoff_state)
                        if ok_app == "REPLAN" and not cancel_current.is_set():
                            ego_after, _, obs_after, _, _ = read_live_measurement()
                            # After backing out, the learned policy may already park from here (no 7.2 m gate).
                            esc_ok, esc_outcome, esc_preview = simulate_pure_sac_2d(
                                sac_model, cfg, target_id, ego_after, extra_obstacles=(), max_steps=400)
                            print(f"[v1.8 MORAI] backed out to ({ego_after.x:.2f},{ego_after.y:.2f},"
                                  f"{math.degrees(ego_after.theta):.0f}deg), SAC preview {esc_outcome}", flush=True)
                            if esc_ok:
                                sac_ready = True
                                publish_world_paths([], esc_preview)
                                break
                            planned = plan_aisle_approach_if_needed(
                                sac_model, cfg, layout, vp, target_id, ego_after, obs_after)
                            approach_poses, handoff_state = ([], None) if planned is None else planned[:2]
                            if planned is not None:
                                publish_world_paths(approach_poses, planned[2])
                            continue
                        if not ok_app or cancel_current.is_set():
                            app_failed = True
                            break
                        ego_after, _, obs_after, _, _ = read_live_measurement()
                        sac_ok_live, sac_live_outcome, sac_live_preview = simulate_pure_sac_2d(
                            sac_model, cfg, target_id, ego_after, extra_obstacles=(), max_steps=300)
                        print(f"[v1.8 MORAI] handoff try {app_try + 1}: stopped at ({ego_after.x:.2f},{ego_after.y:.2f},"
                              f"{math.degrees(ego_after.theta):.0f}deg), planned ({handoff_state.x:.2f},{handoff_state.y:.2f},"
                              f"{math.degrees(handoff_state.theta):.0f}deg), SAC preview {sac_live_outcome}", flush=True)
                        if sac_ok_live:
                            sac_ready = True
                            publish_world_paths([], sac_live_preview)
                            break
                        set_banner("AISLE_APPROACH", f"{target_id}: 도착 자세가 학습 범위 밖 ({sac_live_outcome}) - 통로 접근 다시 계획 중 ...")
                        planned = plan_aisle_approach_if_needed(
                            sac_model, cfg, layout, vp, target_id, ego_after, obs_after, min_handoff_dist_m=2.5)
                        approach_poses, handoff_state = ([], None) if planned is None else planned[:2]
                        if planned is not None:
                            publish_world_paths(approach_poses, planned[2])
                    if not sac_ready:
                        if not cancel_current.is_set():
                            set_banner("SAFE_STOP", f"{target_id}: 통로 접근 중 안전 정지" if app_failed else
                                       f"{target_id}: 학습된 주차를 시작할 수 있는 자세로 못 옴 - 정지 (다른 칸을 고르거나 차를 옮겨 주세요)")
                        active_target_id[0] = None
                        continue

                if not cancel_current.is_set() and not shutdown_event.is_set():
                    execute_pure_sac_parking(target_id)

            except Exception as exc:
                if sender is not None:
                    sender.disarm_after_brake(wire_gear=1, steer_rad=0.0, hold_s=0.3)
                set_banner("ERROR", f"{target_id} 실행 오류: {exc}")
            finally:
                active_target_id[0] = None
                if (args.target is not None and args.one_shot) or args.lap:
                    break
    finally:
        if sender is not None:
            sender.close()
        if udp_lease is not None:
            udp_lease.close()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
