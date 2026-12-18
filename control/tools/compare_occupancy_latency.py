#!/usr/bin/env python3
"""Paired live occupancy timing, read-only; shadow output never reaches control."""
import argparse,json,time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.qos import QoSProfile,ReliabilityPolicy
from std_msgs.msg import String
from vehicle_state_interface_msgs.msg import LidarObstacles,TrackedObstacles


def stamp(msg):return msg.header.stamp.sec*10**9+msg.header.stamp.nanosec


def equal_geometry(a,b):
    if (a.header!=b.header or a.map_id!=b.map_id or a.valid!=b.valid or len(a.objects)!=len(b.objects)):return False
    for x,y in zip(a.objects,b.objects):
        if (x.source_id!=y.source_id or x.motion_verified!=y.motion_verified
                or x.velocity!=y.velocity or x.velocity_uncertainty_mps!=y.velocity_uncertainty_mps):return False
        p=np.array([[p.x,p.y]for p in x.occupied_footprint]);q=np.array([[p.x,p.y]for p in y.occupied_footprint])
        if p.shape!=q.shape or not np.allclose(p,q,rtol=0.,atol=1e-6):return False
    return True


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--seconds',type=float,default=10.)
    ap.add_argument('--name',default='latency_event_compare_20261101');args=ap.parse_args()
    if args.seconds<4 or Path(args.name).name!=args.name:ap.error('Use >=4 seconds and a filename prefix')
    rclpy.init();n=rclpy.create_node('paired_occupancy_latency_observer');started=time.monotonic()
    data={'raw':{},'legacy':{},'event':{}};invalid={'legacy':0,'event':0};timing={}
    qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
    def rx(key,msg):
        now=time.monotonic()
        if now-started<2:return
        if key!='raw' and not msg.valid:invalid[key]+=1;return
        data[key][stamp(msg)]=(now,msg)
    for key,topic,kind in [('raw','/perception/lidar_obstacles',LidarObstacles),
        ('legacy','/safety/current_obstacles',TrackedObstacles),
        ('event','/latency_shadow/current_obstacles',TrackedObstacles)]:
        n.create_subscription(kind,topic,lambda msg,k=key:rx(k,msg),qos)
    def on_timing(msg):
        d=json.loads(msg.data)
        if d.get('source')=='FRESH_SCAN_OCCUPANCY':timing[round(d['source_stamp_s']*1e9)]=d
    n.create_subscription(String,'/latency_shadow/occupancy_timing',on_timing,qos)
    try:
        while time.monotonic()-started<args.seconds:rclpy.spin_once(n,timeout_sec=.02)
        rows=[]
        for key in sorted(data['raw'].keys()&data['legacy'].keys()&data['event'].keys()):
            raw,_=data['raw'][key];old,a=data['legacy'][key];new,b=data['event'][key]
            row=dict(source_stamp_ns=key,legacy_after_raw_ms=(old-raw)*1000.,
                event_after_raw_ms=(new-raw)*1000.,earlier_ms=(old-new)*1000.,
                same_geometry=equal_geometry(a,b),objects=len(b.objects))
            if not row['same_geometry']:
                row['mismatch']={'legacy_source_ids':[o.source_id for o in a.objects],
                    'event_source_ids':[o.source_id for o in b.objects],
                    'header_equal':a.header==b.header,'map_equal':a.map_id==b.map_id,
                    'legacy_footprint_counts':[len(o.occupied_footprint)for o in a.objects],
                    'event_footprint_counts':[len(o.occupied_footprint)for o in b.objects]}
                diffs=[]
                for x,y in zip(a.objects,b.objects):
                    p=np.array([[p.x,p.y]for p in x.occupied_footprint]);q=np.array([[p.x,p.y]for p in y.occupied_footprint])
                    if p.shape==q.shape and p.size:diffs.append(float(np.max(abs(p-q))))
                row['mismatch']['max_paired_point_delta_m']=max(diffs,default=None)
            rows.append(row)
        summary={}
        for name in ('legacy_after_raw_ms','event_after_raw_ms','earlier_ms'):
            values=[r[name]for r in rows]
            summary[name]={'median':float(np.median(values)),'p95':float(np.percentile(values,95))}if values else None
        result=dict(read_only=True,paired_same_scan=True,seconds=args.seconds,matched_scans=len(rows),
            invalid=invalid,summary=summary,geometry_matches=sum(r['same_geometry']for r in rows),rows=rows,
            shadow_processing_samples=list(timing.values()),
            limitations='Receipt timing in one observer; paired live load, stationary/scene scope only. No vehicle commands or synthetic sensor inputs. Not a dynamic-NPC avoidance test.')
        root=Path(__file__).resolve().parents[1]/'verification';root.mkdir(exist_ok=True)
        (root/(args.name+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k]for k in ['matched_scans','geometry_matches','summary','invalid']}))
    finally:n.destroy_node();rclpy.shutdown()


if __name__=='__main__':main()
