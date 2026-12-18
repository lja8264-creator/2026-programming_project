#!/usr/bin/env python3
"""Compare MORAI GNSS/IMU UDP output against the simulator ground-truth pose (read-only, sends nothing).

Truth : /localization/kinematic_state (nav_msgs/Odometry, mgeo_local, from MORAI Ego Status UDP 9094)
GNSS  : MORAI GPS sensor, UDP, NMEA ($G?GGA / $G?RMC)            -> default port 9301
IMU   : MORAI IMU sensor, UDP, '#IMUData$' binary                 -> default port 9302
(packet type is auto-detected, so both sensors may also share one port)

GNSS lat/lon -> UTM 52N (WGS84) -> mgeo_local = UTM - local_origin_in_global (maps/katri/global_info.json).

Every 5 s prints running stats; on Ctrl+C writes summary JSON next to the JSONL log.
  - raw position error, antenna lever-arm (mean error in vehicle frame), error after removing it
  - GNSS latency estimate (along-track error vs speed slope), update rates
  - IMU yaw vs truth yaw (offset, spread)
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import select
import socket
import struct
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- geodesy
_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)
_EP2 = _E2 / (1 - _E2)
_K0 = 0.9996


def latlon_to_utm(lat_deg: float, lon_deg: float, zone: int = 52) -> tuple[float, float]:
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


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ---------------------------------------------------------------- parsers
def _nmea_deg(v: str, hemi: str) -> float:
    d = int(float(v) / 100)
    deg = d + (float(v) - 100 * d) / 60.0
    return -deg if hemi in ("S", "W") else deg


def parse_nmea(data: bytes) -> dict | None:
    out: dict = {}
    for line in data.decode("ascii", "ignore").replace("\r", "\n").split("\n"):
        f = line.strip().split("*")[0].split(",")
        if len(f) < 6 or not f[0].startswith("$"):
            continue
        try:
            if f[0].endswith("GGA") and f[2] and f[4]:
                out.update(lat=_nmea_deg(f[2], f[3]), lon=_nmea_deg(f[4], f[5]),
                           fix=int(f[6] or 0), sats=int(f[7] or 0), alt=float(f[9] or 0), utc=f[1])
            elif f[0].endswith("RMC") and f[3] and f[5]:
                out.setdefault("lat", _nmea_deg(f[3], f[4]))
                out.setdefault("lon", _nmea_deg(f[5], f[6]))
                if len(f) > 8 and f[7]:
                    out["sog_mps"] = float(f[7]) * 0.514444
                if len(f) > 8 and f[8]:
                    out["cog_deg"] = float(f[8])
        except ValueError:
            continue
    return out if "lat" in out else None


def parse_imu(data: bytes) -> dict | None:
    # MORAI R1 layout (115 B): '#IMUData$'(9) + len(4)=88 + aux(12) + 11 doubles + '\r\n'
    #   [0] reserved, [1:5] quaternion w,x,y,z, [5:8] angular vel x,y,z, [8:11] linear accel x,y,z
    if not data.startswith(b"#IMUData$") or len(data) < 25 + 88:
        return None
    v = struct.unpack_from("<11d", data, 25)
    qw, qx, qy, qz = v[1:5]
    if not all(math.isfinite(x) for x in v) or abs(math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz) - 1.0) > 0.02:
        return None
    yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return dict(yaw=yaw, wz=v[7], ax=v[8], ay=v[9], off=33)


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ports", type=int, nargs="+", default=[9301, 9302])
    ap.add_argument("--bind", default="127.0.0.1")
    ap.add_argument("--global-info", type=Path,
                    default=Path(__file__).resolve().parents[1] / "src/morai_navigation/maps/katri/global_info.json")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--duration", type=float, default=0.0, help="stop after N s (0 = until Ctrl+C)")
    args = ap.parse_args()

    gi = json.loads(args.global_info.read_text())
    ox, oy = float(gi["local_origin_in_global"][0]), float(gi["local_origin_in_global"][1])
    zone = 52
    if "+zone=" in gi.get("global_coordinate_system", ""):
        zone = int(gi["global_coordinate_system"].split("+zone=")[1].split()[0])

    out = args.out or Path(__file__).resolve().parents[1] / f"verification/gnss_compare/gnss_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    logf = out.open("w")

    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data

    rclpy.init()
    node = rclpy.create_node("gnss_truth_compare")
    lock = threading.Lock()
    truth_t: deque = deque(maxlen=4000)
    truth_v: deque = deque(maxlen=4000)

    def on_odom(m: Odometry) -> None:
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        with lock:
            truth_t.append(time.monotonic())
            truth_v.append((p.x, p.y, yaw, m.twist.twist.linear.x))

    node.create_subscription(Odometry, "/localization/kinematic_state", on_odom, qos_profile_sensor_data)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    def truth_at(t: float):
        with lock:
            if len(truth_t) < 2 or t < truth_t[0] - 0.05 or t > truth_t[-1] + 0.2:
                return None
            ts = list(truth_t)
            i = bisect.bisect_left(ts, t)
            if i <= 0:
                return truth_v[0]
            if i >= len(ts):
                return truth_v[-1]
            t0, t1 = ts[i - 1], ts[i]
            a, b = truth_v[i - 1], truth_v[i]
        w = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        return (a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1]), a[2] + w * wrap(b[2] - a[2]), a[3] + w * (b[3] - a[3]))

    socks = []
    for p in args.ports:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind((args.bind, p))
        s.setblocking(False)
        socks.append(s)
    print(f"[gnss-compare] listening UDP {args.bind}:{args.ports} | origin UTM{zone} ({ox:.3f},{oy:.3f}) | log {out}", flush=True)

    gnss: list[tuple] = []  # (t, ex_world, ey_world, yaw_true, v_true, gx, gy)
    imu: list[tuple] = []   # (t, yaw_err)
    rates = {"gnss": deque(maxlen=200), "imu": deque(maxlen=400)}
    unknown = 0
    t_start = time.monotonic()
    last_print = t_start

    def summary() -> dict:
        res: dict = {"gnss_samples": len(gnss), "imu_samples": len(imu)}
        for k, dq in rates.items():
            if len(dq) > 2:
                res[f"{k}_hz"] = round((len(dq) - 1) / (dq[-1] - dq[0]), 1)
        if gnss:
            g = np.array([r[:5] for r in gnss])
            ex, ey, yaw, v = g[:, 1], g[:, 2], g[:, 3], g[:, 4]
            # error in vehicle frame (lon = forward, lat = left)
            lon = np.cos(yaw) * ex + np.sin(yaw) * ey
            lat = -np.sin(yaw) * ex + np.cos(yaw) * ey
            raw = np.hypot(ex, ey)
            res["raw_err_m"] = dict(mean=round(float(raw.mean()), 3), p95=round(float(np.percentile(raw, 95)), 3), max=round(float(raw.max()), 3))
            slow = np.abs(v) < 0.3
            src = slow if slow.sum() >= 5 else np.ones_like(slow)
            lever = (float(lon[src].mean()), float(lat[src].mean()))
            res["antenna_offset_vehicle_frame_m"] = dict(forward=round(lever[0], 3), left=round(lever[1], 3), from_n=int(src.sum()))
            rl, rt = lon - lever[0], lat - lever[1]
            corr = np.hypot(rl, rt)
            res["err_after_offset_m"] = dict(mean=round(float(corr.mean()), 3), std_lon=round(float(rl.std()), 3), std_lat=round(float(rt.std()), 3),
                                            p95=round(float(np.percentile(corr, 95)), 3), max=round(float(corr.max()), 3))
            mv = np.abs(v) > 0.8
            if mv.sum() >= 10:
                slope = float(np.polyfit(v[mv], rl[mv], 1)[0])
                res["gnss_latency_est_s"] = round(-slope, 3)
        if imu:
            e = np.array([r[1] for r in imu])
            off = math.atan2(float(np.sin(e).mean()), float(np.cos(e).mean()))
            d = np.degrees(np.array([wrap(x - off) for x in e]))
            res["imu_yaw_minus_truth_deg"] = dict(offset=round(math.degrees(off), 2), std=round(float(d.std()), 3), p95_abs=round(float(np.percentile(np.abs(d), 95)), 3))
        res["unknown_packets"] = unknown
        return res

    try:
        while rclpy.ok():
            if args.duration and time.monotonic() - t_start > args.duration:
                break
            r, _, _ = select.select(socks, [], [], 0.2)
            for s in r:
                try:
                    data, _ = s.recvfrom(65535)
                except BlockingIOError:
                    continue
                t = time.monotonic()
                g = parse_nmea(data) if data[:1] == b"$" else None
                im = None if g else parse_imu(data)
                tr = truth_at(t)
                if g is not None:
                    rates["gnss"].append(t)
                    ux, uy = latlon_to_utm(g["lat"], g["lon"], zone)
                    gx, gy = ux - ox, uy - oy
                    rec = {"k": "gnss", "t": round(t - t_start, 4), "gx": round(gx, 4), "gy": round(gy, 4), **{k: g[k] for k in ("fix", "sats", "sog_mps", "cog_deg") if k in g}}
                    if tr is not None:
                        rec.update(tx=round(tr[0], 4), ty=round(tr[1], 4), tyaw=round(tr[2], 5), tv=round(tr[3], 3))
                        gnss.append((t, gx - tr[0], gy - tr[1], tr[2], tr[3], gx, gy))
                    logf.write(json.dumps(rec) + "\n")
                elif im is not None:
                    rates["imu"].append(t)
                    rec = {"k": "imu", "t": round(t - t_start, 4), "yaw": round(im["yaw"], 5), "wz": round(im["wz"], 4), "off": im["off"]}
                    if tr is not None:
                        rec["tyaw"] = round(tr[2], 5)
                        imu.append((t, wrap(im["yaw"] - tr[2])))
                    logf.write(json.dumps(rec) + "\n")
                else:
                    unknown += 1
                    if unknown <= 5:
                        print(f"[gnss-compare] unknown packet ({len(data)} B): {data[:48]!r}", flush=True)
                        logf.write(json.dumps({"k": "unknown", "len": len(data), "head": data[:64].hex()}) + "\n")
            now = time.monotonic()
            if now - last_print >= 5.0:
                last_print = now
                logf.flush()
                with lock:
                    have_truth = len(truth_t) > 0 and now - truth_t[-1] < 1.0
                print(f"[gnss-compare] t={now - t_start:5.0f}s truth={'OK' if have_truth else 'NONE'} {json.dumps(summary(), ensure_ascii=False)}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        res = summary()
        res["log"] = str(out)
        out.with_suffix(".summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print("[gnss-compare] SUMMARY " + json.dumps(res, ensure_ascii=False), flush=True)
        logf.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
