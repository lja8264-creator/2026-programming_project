#!/usr/bin/env python3
"""Read-only drive trace at 10 Hz: GNSS pose (used for driving), MORAI truth (debug only, if published),
heading source, steering/speed command, nearest local-path lateral/heading error, controller stop reason."""
import json, math, sys, time, rclpy
from std_msgs.msg import String
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
import numpy as np
from vehicle_state_interface_msgs.msg import CmdAndPoseVel, VehicleControl, TrackedObstacles
from rclpy.qos import qos_profile_sensor_data
out = open(sys.argv[1], 'a', buffering=1)
rclpy.init(); n = rclpy.create_node('drive_trace_recorder'); S = {}
def yaw(q): return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
def put(k): return lambda m: S.__setitem__(k, m)
n.create_subscription(CmdAndPoseVel, '/vehicle/state', put('st'), 10)
n.create_subscription(Odometry, '/debug/morai_truth_pose', put('truth'), qos_profile_sensor_data)
n.create_subscription(String, '/localization/gnss_status', put('gs'), 10)
n.create_subscription(String, '/navigation/controller_status', put('cs'), 10)
n.create_subscription(String, '/tunnel_lane/status', put('ts'), 10)
n.create_subscription(VehicleControl, '/vehicle/control_cmd', put('cmd'), 10)
n.create_subscription(Path, '/planning/local_path', put('path'), 10)
n.create_subscription(PoseStamped, '/planning/lookahead', put('la'), 10)
n.create_subscription(String, '/planning/execution_status', put('es'), 10)
n.create_subscription(TrackedObstacles, '/safety/current_obstacles', put('obs'), qos_profile_sensor_data)
n.create_subscription(String, '/planning/selection_status', put('sel'), 10)
def tick():
    st = S.get('st')
    if st is None: return
    x, y, h = st.pose.position.x, st.pose.position.y, yaw(st.pose.orientation)
    r = dict(t=round(time.time(), 2), x=round(x, 2), y=round(y, 2), yaw=round(math.degrees(h), 2),
             v=round(st.twist.linear.x, 2), valid=st.status)
    tr = S.get('truth')
    if tr is not None:
        p = tr.pose.pose.position; th = yaw(tr.pose.pose.orientation)
        dx, dy = x - p.x, y - p.y
        r.update(tx=round(p.x, 2), ty=round(p.y, 2), tyaw=round(math.degrees(th), 2),
                 yaw_err=round(math.degrees(math.atan2(math.sin(h-th), math.cos(h-th))), 2),
                 along_err=round(dx*math.cos(th)+dy*math.sin(th), 2), left_err=round(-dx*math.sin(th)+dy*math.cos(th), 2))
    try:
        g = json.loads(S['gs'].data); r.update(hsrc=g.get('heading_source'), hoff=g.get('heading_offset_deg'),
            tp=g.get('teleports'), refr=g.get('imu_refreshes'), mode=g.get('status'))
    except Exception: pass
    c = S.get('cmd')
    if c is not None: r.update(steer=round(math.degrees(c.steering_tire_angle), 2), tgt=round(c.target_speed_mps, 2), stop=c.stop)
    try:
        cs = json.loads(S['cs'].data); r.update(cs=cs.get('message'), trk=cs.get('speed_limit_sources'),
            safe_cap=(cs.get('safety') or {}).get('speed_cap_mps'))
    except Exception: pass
    try:
        es = json.loads(S['es'].data)
        r.update(jry=es.get('junction_rear_yield'), jfollow=es.get('junction_follow_without_stop'), jlead=es.get('junction_lead_follow'))
        r.update(es_reason=es.get('reason'), st_age=es.get('checked_state_age_s'), ob_age=es.get('checked_sensor_age_s'),
                 proc_ms=es.get('processing_ms'), chain=es.get('speed_chain'),
                 cv_road=(es.get('road_curve_preview') or {}).get('limit_mps'),
                 cv_tight=(es.get('selected_tracking_curve_preview') or {}).get('limit_mps'),
                 pend=es.get('pending_candidate_reason'), cand_age=es.get('candidate_age_s'), held_age=es.get('held_generation_age_s'),
                 retained=es.get('retained_while_replanning'), gen=es.get('source_generation_stamp_s'), search=es.get('search_status'), ext=es.get('global_follow_extension'))
    except Exception: pass
    try: r.update(auth=json.loads(S['ts'].data).get('authority'))
    except Exception: pass
    ob = S.get('obs')
    if ob is not None:
        near = []
        for o in ob.objects:
            ox, oy = o.pose.position.x, o.pose.position.y
            if math.hypot(ox-x, oy-y) <= 30.:
                fp = [(q.x, q.y) for q in o.occupied_footprint]
                near.append(dict(c=[round(ox, 2), round(oy, 2)], s=[round(o.size.x, 2), round(o.size.y, 2), round(o.size.z, 2)],
                                 part=o.partial_observation, fp=[[round(a, 2), round(b, 2)] for a, b in fp]))
        r['obs'] = near; r['obs_age'] = round(time.time() - (ob.header.stamp.sec + ob.header.stamp.nanosec*1e-9), 3)
    try:
        sel = json.loads(S['sel'].data); g = sel.get('global_path_safety') or {}
        r.update(pjry=sel.get('junction_rear_yield'), pjlead=sel.get('junction_lead_follow'), pjfollow=sel.get('junction_follow_without_stop'), pjrej=sel.get('junction_lead_reject'))
        r.update(sel_reason=sel.get('selection_reason'), g_blocked=g.get('blocked'), g_valid=g.get('execution_valid'),
                 g_reason=g.get('reason'), g_horizon=g.get('evaluated_horizon_m'), red=sel.get('advisory_red_count'))
    except Exception: pass
    pth = S.get('path')
    if pth is not None and len(pth.poses) >= 2:
        best = None
        for a, b in zip(pth.poses, pth.poses[1:]):
            ax, ay, bx, by = a.pose.position.x, a.pose.position.y, b.pose.position.x, b.pose.position.y
            vx, vy = bx-ax, by-ay; L2 = vx*vx+vy*vy
            if L2 < 1e-9: continue
            t = max(0., min(1., ((x-ax)*vx+(y-ay)*vy)/L2)); d = math.hypot(x-ax-t*vx, y-ay-t*vy)
            if best is None or d < best[0]:
                ph = math.atan2(vy, vx); side = math.copysign(1, vx*(y-ay)-vy*(x-ax)); best = (d, side*d, ph)
        if best:
            r.update(lat=round(best[1], 2), path_hdg_err=round(math.degrees(math.atan2(math.sin(h-best[2]), math.cos(h-best[2]))), 2))
    try:
        # Path geometry in the vehicle frame: lateral (left +) at 10/20/30 m
        # of arc ahead, max curvature over the next 60 m, lookahead target.
        if pth is not None and len(pth.poses) >= 3:
            P = np.array([[q.pose.position.x, q.pose.position.y] for q in pth.poses])
            c, sn = math.cos(h), math.sin(h); d = P - [x, y]
            loc = np.c_[d[:, 0]*c + d[:, 1]*sn, -d[:, 0]*sn + d[:, 1]*c]
            i0 = int(np.argmin(np.hypot(*d.T))); Q = P[i0:]
            if len(Q) >= 3:
                s_ = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
                hd = np.unwrap(np.arctan2(np.gradient(Q[:, 1]), np.gradient(Q[:, 0])))
                k = np.gradient(hd, s_) if s_[-1] > 1 else np.zeros(len(Q))
                m = s_ <= 60.
                r['pk'] = round(float(k[m][np.argmax(np.abs(k[m]))]), 4)
                r['plat'] = [round(float(np.interp(a, s_, loc[i0:, 1])), 2) if a <= s_[-1] else None for a in (10., 20., 30.)]
                r['pn'] = len(P); r['plen'] = round(float(s_[-1]), 1)
        la = S.get('la')
        if la is not None:
            dx, dy = la.pose.position.x - x, la.pose.position.y - y
            r['la'] = [round(dx*math.cos(h) + dy*math.sin(h), 2), round(-dx*math.sin(h) + dy*math.cos(h), 2)]
    except Exception: pass
    out.write(json.dumps(r, ensure_ascii=False) + '\n')
n.create_timer(.1, tick)
rclpy.spin(n)
