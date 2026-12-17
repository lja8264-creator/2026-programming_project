"""Parking-lot search lap: path from MGeo aisle links + low-speed pure pursuit.

Lap (user request 2026-12-16): one full lap of the ring aisle, then the ring again up to the east side and in
through the middle aisle. Path = MGeo lane centrelines of the lot (mgeo_local):

  041_0 (entrance) -> 750 -> 645 -> 042_0 -> 648 -> 752 -> 749 -> 753 -> 063_0      ring, one lap
  -> 750 -> 645, then a 5.5 m-radius right turn into the middle aisle and along its centre line   second pass

The mapped middle-aisle links are not used for the second pass: 647 turns at about 2.5 m radius (tighter than the
car, 3.7 m at 36.25 deg) and 646 runs 1.5 m from the north bay row in a 6.35 m aisle (checked against the RL
lot's allowed region). The middle pass is the aisle centre line (646 shifted 1.67 m south) joined to the east
aisle (645 direction) by an arc; the whole lap keeps the body inside the lot's allowed region with >= 0.25 m.

The road stack cannot drive here (its executor rejects the lot as OUTSIDE_MAPPED_ROAD), so the RL parking
runner follows this path itself while it holds the UDP 9093 lease. Used by run_morai_v18_sac.py --lap.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

LAP_LINKS = ['A2256W000041_0', 'A2256W000750', 'A2256W000645', 'A2256W000042_0', 'A2256W000648',
             'A2256W000752', 'A2256W000749', 'A2256W000753', 'A2256W000063_0',
             'A2256W000750', 'A2256W000645']
EAST_AISLE_HEADING_DEG = -118.    # 645 / 042_0 straight part
MIDDLE_HEADING_DEG = 151.         # 646
MIDDLE_SHIFT_M = 1.67             # 646 -> aisle centre (free 1.5 m north / 4.85 m south of the link)
CORNER_RADIUS_M = 5.5


def default_link_set() -> Path:
    ws = Path(__file__).resolve().parents[2]
    for p in (ws / 'install/morai_navigation/share/morai_navigation/maps/katri/link_set.json',
              ws / 'src/morai_navigation/maps/katri/link_set.json'):
        if p.is_file():
            return p
    raise FileNotFoundError('MGeo link_set.json not found')


def _unit(deg: float) -> np.ndarray:
    return np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])


USER_PATH = Path(__file__).resolve().parents[1] / 'configs/v18/lap_path_user.json'
LOT_JSON = Path(__file__).resolve().parents[1] / 'configs/v18/morai_lot_main.json'
MIN_TURN_RADIUS_M = 3.0      # over a 2 m chord; the built-in lap has 3.3 m corners that the follower cuts (drives fine)
MIN_CLEARANCE_M = 0.10       # body to bays / lot boundary along an edited path


def load_user_points(path: Path | None = None) -> np.ndarray | None:
    """Control points the user drew in the parking GUI (mgeo_local), or None when there are none."""
    try:
        d = json.loads(Path(path or USER_PATH).read_text())
        pts = np.asarray(d['points'], float)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if d.get('frame', 'mgeo_local') != 'mgeo_local' or pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        return None
    return pts if np.isfinite(pts).all() else None


def save_user_points(points, path: Path | None = None) -> None:
    path = Path(path or USER_PATH)
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps({'frame': 'mgeo_local', 'points': [[round(float(x), 3), round(float(y), 3)] for x, y in points],
                               'note': 'parking search lap control points, edited in parking_gui.py'}, indent=1))
    tmp.replace(path)


def smooth_path(ctrl, step_m: float = .25) -> np.ndarray:
    """Catmull-Rom (centripetal) curve through the control points, resampled every step_m."""
    c = np.asarray(ctrl, float)
    c = c[np.r_[True, np.linalg.norm(np.diff(c, axis=0), axis=1) > .05]]
    if len(c) < 2:
        return c
    ext = np.vstack([2 * c[0] - c[1], c, 2 * c[-1] - c[-2]])
    out = [c[:1]]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        t0 = 0.; t1 = t0 + np.linalg.norm(p1 - p0) ** .5; t2 = t1 + np.linalg.norm(p2 - p1) ** .5; t3 = t2 + np.linalg.norm(p3 - p2) ** .5
        n = max(2, int(np.linalg.norm(p2 - p1) / .1))
        t = np.linspace(t1, t2, n)[1:, None]
        a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
        b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
        out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    raw = np.vstack(out)
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    q = np.arange(0., s[-1], step_m)
    return np.c_[np.interp(q, s, raw[:, 0]), np.interp(q, s, raw[:, 1])]


def default_control_points(spacing_m: float = 5., corner_spacing_m: float = 1.5) -> np.ndarray:
    """The built-in lap thinned to editable control points (start of the user's editing): every spacing_m on
    straights, every corner_spacing_m where the lap turns (radius < 10 m) so the smoothed curve keeps the corners."""
    path, _ = build_lap_path(use_user=False)
    hd = np.unwrap(np.arctan2(*np.gradient(path, axis=0).T[::-1]))
    turn = np.abs(np.gradient(hd)) / .25 > .1               # curvature > 0.1 1/m
    idx = [0]; acc = 0.
    for i in range(1, len(path) - 1):
        acc += .25
        if acc >= (corner_spacing_m if turn[max(0, i - 8):i + 8].any() else spacing_m):
            idx.append(i); acc = 0.
    idx.append(len(path) - 1)
    return path[idx]


def check_path(path_world: np.ndarray, step_m: float = .25) -> list[tuple[int, str]]:
    """Problems of a lap polyline: [(index, reason)], reason 'turn' (tighter than MIN_TURN_RADIUS_M) or
    'body' (car body within MIN_CLEARANCE_M of a bay or of the lot boundary). Empty list = drivable."""
    import shapely
    import sys
    src = str(Path(__file__).resolve().parents[1] / 'src')
    if src not in sys.path:
        sys.path.insert(0, src)
    from parking_v18.config import load_v18_config
    from parking_v18.geometry.collision import TargetBayCollisionScene
    from parking_v18.geometry.lot_map import ParkingLotLayout
    from parking_v18.vehicle.kinematics import VehicleParams, VehicleState, body_polygon
    cfg = load_v18_config(); vp = VehicleParams.from_config(cfg); layout = ParkingLotLayout.load(cfg)
    first = layout.selectable_rear_bays()[0]
    scene = TargetBayCollisionScene(layout, first.id, vp, epsilon_m=1e-6)
    region = scene.map_allowed_region.difference(shapely.Polygon(first.vertices)).buffer(-MIN_CLEARANCE_M)
    shapely.prepare(region)
    meta = json.loads(LOT_JSON.read_text())['meta']
    o = np.asarray(meta['world_origin'], float); yaw = float(meta['world_yaw'])
    rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    p = (np.asarray(path_world, float) - o) @ rot          # lot frame
    bad = []
    if len(p) < 3:
        return [(0, 'turn')]
    w = max(1, int(1. / step_m))                          # curvature over a 2 m chord
    for i in range(w, len(p) - w):
        a, b, c = p[i - w], p[i], p[i + w]
        ab, bc, ca = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c)
        area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        if area2 > 1e-9 and ab * bc * ca / (2 * area2) < MIN_TURN_RADIUS_M:
            bad.append((i, 'turn'))
    head = np.arctan2(*np.gradient(p, axis=0).T[::-1])
    for i in range(0, len(p), 2):
        st = VehicleState(x=float(p[i, 0]), y=float(p[i, 1]), theta=float(head[i]), v=0., delta=0., engaged_gear=1)
        if not region.covers(shapely.Polygon(body_polygon(st, vp))):
            bad.append((i, 'body'))
    return sorted(bad)


def check_path_any(path_world) -> list[tuple[int, str]]:
    """check_path in this interpreter, or in the parking venv when shapely / parking_v18 are not importable
    here (the GUI runs on the system python of the ROS launch). Raises if neither can run the check."""
    try:
        import shapely  # noqa: F401
    except ImportError:
        import subprocess, sys
        venv = Path(__file__).resolve().parents[2] / '.venv-parking/bin/python'
        code = ('import sys, json; sys.path.insert(0, %r); import lot_lap, numpy as np; '
                'print(json.dumps(lot_lap.check_path(np.asarray(json.load(sys.stdin), float))))' % str(Path(__file__).resolve().parent))
        r = subprocess.run([str(venv), '-c', code], input=json.dumps(np.asarray(path_world, float).tolist()),
                           capture_output=True, text=True, timeout=60, env={'PATH': '/usr/bin:/bin', 'HOME': str(Path.home())})
        if r.returncode != 0:
            raise RuntimeError(f'path check failed in {venv}: {r.stderr.strip().splitlines()[-1:] }')
        return [(int(i), str(k)) for i, k in json.loads(r.stdout.strip().splitlines()[-1])]
    return check_path(path_world)


def build_lap_path(link_set: Path | None = None, step_m: float = .25, use_user: bool = True) -> tuple[np.ndarray, int]:
    """Dense world polyline (N,2) of the lap and the index where the middle-aisle pass begins.

    A path the user saved from the parking GUI (USER_PATH) replaces the built-in lap; its 'middle' index is the
    end of the path (the whole of it is the user's route)."""
    if use_user:
        user = load_user_points()
        if user is not None:
            path = smooth_path(user, step_m)
            return path, len(path)
    rows = {r['idx']: np.asarray(r['points'], float)[:, :2] for r in json.loads(Path(link_set or default_link_set()).read_text())}
    ring = np.vstack([rows[k] for k in LAP_LINKS])
    # middle aisle centre line and the arc from the east aisle into it
    u, v = _unit(EAST_AISLE_HEADING_DEG), _unit(MIDDLE_HEADING_DEG)
    m646 = rows['A2256W000646']
    c0 = m646[0] + MIDDLE_SHIFT_M * np.array([v[1], -v[0]])
    a0 = rows['A2256W000645'][-1]
    a, _ = np.linalg.solve(np.c_[u, -v], c0 - a0); x = a0 + a * u
    t = CORNER_RADIUS_M * math.tan(math.acos(float(np.clip(u @ v, -1, 1))) / 2)
    t1, t2 = x - t * u, x + t * v
    cen = t1 + CORNER_RADIUS_M * np.array([u[1], -u[0]])          # right turn: centre on the right
    q0 = math.atan2(*(t1 - cen)[::-1]); q1 = math.atan2(*(t2 - cen)[::-1])
    while q1 > q0: q1 -= 2 * math.pi
    arc = cen + CORNER_RADIUS_M * np.c_[np.cos(np.linspace(q0, q1, 40)), np.sin(np.linspace(q0, q1, 40))]
    end = m646[-1] + MIDDLE_SHIFT_M * np.array([v[1], -v[0]]) - 1. * v
    straight = t2 + np.outer(np.arange(step_m, float((end - t2) @ v), step_m), v)
    # ring points up to the start of the turn (projection on the east-aisle direction)
    keep = len(ring)
    for i in range(len(ring) - 1, -1, -1):
        if (ring[i] - t1) @ u < -.1:
            keep = i + 1; break
    raw = np.vstack([ring[:keep], t1, arc, straight])
    raw = raw[np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > .05]]
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    q = np.arange(0., s[-1], step_m)
    path = np.c_[np.interp(q, s, raw[:, 0]), np.interp(q, s, raw[:, 1])]
    return path, int(np.searchsorted(q, s[keep]))


class LapFollower:
    """Pure pursuit along the lap with a forward-only progress index (the path passes the ring twice)."""

    def __init__(self, path: np.ndarray, wheelbase_m: float, max_steer_rad: float, speed_mps: float = 1.4,
                 lat_accel_mps2: float = .8, min_speed_mps: float = .45, step_m: float = .25):
        self.path = np.asarray(path, float); self.L = float(wheelbase_m); self.max_steer = float(max_steer_rad)
        self.speed = float(speed_mps); self.lat = float(lat_accel_mps2); self.vmin = float(min_speed_mps)
        self.step = float(step_m); self.i = 0
        d = np.gradient(self.path, axis=0); dd = np.gradient(d, axis=0)
        k = np.abs(d[:, 0] * dd[:, 1] - d[:, 1] * dd[:, 0]) / np.maximum(np.hypot(d[:, 0], d[:, 1]) ** 3, 1e-9)
        # curvature looked ahead 4 m so the car slows before the corner, not in it
        w = max(1, int(4. / self.step))
        self.kahead = np.array([k[j:j + w].max() for j in range(len(k))])
        self.length = (len(self.path) - 1) * self.step

    def locate(self, x: float, y: float) -> int:
        """Nearest index within a short window ahead of the current index (never jumps to the other pass)."""
        lo, hi = max(0, self.i - 8), min(len(self.path), self.i + int(6. / self.step))
        j = lo + int(np.argmin(np.hypot(self.path[lo:hi, 0] - x, self.path[lo:hi, 1] - y)))
        self.i = max(self.i, j)
        return self.i

    def cross_track(self, x: float, y: float) -> float:
        return float(np.hypot(self.path[self.i, 0] - x, self.path[self.i, 1] - y))

    @property
    def done(self) -> bool:
        return self.i >= len(self.path) - 2

    @property
    def remaining_m(self) -> float:
        return (len(self.path) - 1 - self.i) * self.step

    def command(self, x: float, y: float, theta: float, v: float) -> tuple[float, float]:
        """(speed m/s, steer rad) for the rear-axle pose (x, y, theta)."""
        i = self.locate(x, y)
        look = 1.8 + .5 * abs(v)
        j = min(len(self.path) - 1, i + max(1, int(look / self.step)))
        dx, dy = self.path[j, 0] - x, self.path[j, 1] - y
        c, s = math.cos(theta), math.sin(theta)
        lx, ly = dx * c + dy * s, -dx * s + dy * c
        ld2 = max(lx * lx + ly * ly, .6)
        steer = math.atan2(2. * self.L * ly, ld2) if lx > .05 else math.copysign(self.max_steer, ly or 1.)
        steer = float(np.clip(steer, -self.max_steer, self.max_steer))
        spd = min(self.speed, math.sqrt(self.lat / max(self.kahead[i], 1e-3)))
        spd = min(spd, .35 + .5 * self.remaining_m)          # roll to a stop at the end of the lap
        if abs(steer) > .45: spd = min(spd, .6)
        return max(self.vmin if self.remaining_m > .5 else 0., spd), steer
