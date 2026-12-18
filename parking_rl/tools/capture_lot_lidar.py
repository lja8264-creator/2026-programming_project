#!/usr/bin/env python3
"""One-shot check (read-only): overlay a few LiDAR scans on the RL lot bays, save a PNG.

Shows whether parked cars (object points, red) sit inside the mapped bay outlines.
Usage: python3 rear_parking/tools/capture_lot_lidar.py [out.png]
"""
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from vehicle_state_interface_msgs.msg import CmdAndPoseVel

ROOT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / 'verification/parking_supervisor/lot_lidar_overlay.png'
rclpy.init(); n = rclpy.create_node('lot_lidar_capture')
st = [None]; clouds = []
n.create_subscription(CmdAndPoseVel, '/vehicle/state', lambda m: st.__setitem__(0, m),
                      QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
def on_cloud(m):
    if st[0] is not None and st[0].status == CmdAndPoseVel.VALID: clouds.append((m, st[0]))
n.create_subscription(PointCloud2, '/velodyne_points', on_cloud, qos_profile_sensor_data)
t = time.time()
while time.time() - t < 15 and len(clouds) < 10: rclpy.spin_once(n, timeout_sec=.2)
if not clouds: sys.exit('no LiDAR/vehicle state received')
W = []; H = []
for m, s in clouds:
    q = s.pose.orientation; yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    p = point_cloud2.read_points_numpy(m, field_names=('x', 'y', 'z'), skip_nans=True).astype(float)
    bx = p[:, 0] + 1.07; by = p[:, 1] - .01; h = p[:, 2]
    r = np.hypot(bx, by); k = (r > 2.5) & (r < 30); bx, by, h, r = bx[k], by[k], h[k], r[k]
    h = h - np.percentile(h[(r > 4) & (r < 15)], 20)
    c, si = math.cos(yaw), math.sin(yaw); x, y = s.pose.position.x, s.pose.position.y
    W.append(np.stack([x + c * bx - si * by, y + si * bx + c * by], 1)); H.append(h)
W = np.concatenate(W); H = np.concatenate(H)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm; from matplotlib.patches import Polygon
for f in ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'):
    if Path(f).exists(): fm.fontManager.addfont(f); plt.rcParams['font.family'] = [fm.FontProperties(fname=f).get_name()]; break
lot = json.loads((ROOT / 'configs/v18/morai_lot_main.json').read_text())
o = np.array(lot['meta']['world_origin']); a = lot['meta']['world_yaw']; R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
fig, ax = plt.subplots(figsize=(12, 11))
g = np.abs(H) < .15; ob = (H > .3) & (H < 2.2)
ax.scatter(W[g, 0], W[g, 1], s=.3, c='#bbbbbb', label='바닥 점')
ax.scatter(W[ob, 0], W[ob, 1], s=1.2, c='#d62728', label='물체 점 (0.3~2.2 m)')
for b in lot['bays']:
    w = np.asarray(b['polygon']) @ R.T + o
    sel = b['catalog_state'] == 'selectable' and b['parking_style'] != 'parallel'
    ax.add_patch(Polygon(w, closed=True, fill=False, ec='#1f77b4' if sel else '#999999', lw=1.6 if sel else .6))
    if sel:
        c = w.mean(0); ax.text(c[0], c[1], b['id'].replace('angled_', 'A').replace('bay_', 'B'), ha='center', va='center', fontsize=8, color='#1f77b4', weight='bold')
s = clouds[-1][1]; ax.plot(s.pose.position.x, s.pose.position.y, 'b^', ms=12, label='내 차')
ax.set_aspect('equal'); ax.set_xlim(-14, 44); ax.set_ylim(1010, 1076); ax.legend(loc='lower left'); ax.grid(alpha=.2)
ax.set_title(f'라이다 {len(clouds)}스캔 + 지도 주차칸 (파랑=강화학습 대상 칸)')
out.parent.mkdir(parents=True, exist_ok=True); plt.tight_layout(); plt.savefig(out, dpi=110); print(out)
