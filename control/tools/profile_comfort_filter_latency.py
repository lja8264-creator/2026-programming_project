#!/usr/bin/env python3
"""Read-only paired replay of the recorded slow comfort filter, no ROS init."""
import json,math,time,types
from pathlib import Path
import numpy as np
from replay_offroad_comfort_filter import decode_json_occupancy,yaw_from_quaternion,stamp
import morai_navigation.offroad_comfort_filter as module
from morai_common.safety import VehicleEnvelope


def main():
    root=Path(__file__).resolve().parents[1];v=root/'verification'
    m=json.loads((v/'latency_remaining_live_20261101_result.json').read_text())['last_messages'];e=m['execution']
    wanted={'state':e['checked_state_stamp_s'],'objects':e['checked_obstacle_stamp_s'],
            'candidate':e['source_generation_stamp_s']};found={}
    for line in (v/'latency_remaining_live_20261101_inputs.jsonl').open():
        row=json.loads(line);key=row['key']
        if key in wanted and stamp(row['data'])==wanted[key]:found[key]=row['data']
    exact=len(found)==3
    if not exact:found={k:m[k]for k in wanted}
    state=found['state'];p=state['pose']['position'];pose=np.array([p['x'],p['y'],
        yaw_from_quaternion(state['pose']['orientation']),state['twist']['linear']['x']])
    now=(e['checked_state_stamp_s']+e['checked_state_age_s'] if exact else
         max(stamp(found['state']),stamp(found['objects']))+.01)
    objects=decode_json_occupancy(found['objects'],now)
    tagged=[dict(o,coasting=bool(s['coasting']),association_uncertainty_m=s['uncertainty_m'],
        unverified_motion=not s['motion_verified'] and math.hypot(s['velocity']['x'],s['velocity']['y'])>0.)
        for o,s in zip(objects,found['objects']['objects'])]
    poses=found['candidate']['poses'];xy=np.array([[p['pose']['position'][k]for k in ['x','y']]for p in poses])
    yaw=np.unwrap(np.array([yaw_from_quaternion(p['pose']['orientation'])for p in poses]))
    begin=max(0,int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)))-1);xy,yaw=xy[begin:],yaw[begin:]
    folder=root/'src/morai_navigation/maps/katri'
    f=module.OffroadComfortFilter(json.loads((folder/'link_set.json').read_text()),
        json.loads((folder/'object_set.json').read_text()),.25)
    archive=types.ModuleType('morai_navigation._legacy_comfort_latency');archive.__package__='morai_navigation'
    exec((v/'latency_before_20261101/offroad_comfort_filter.py').read_text(),archive.__dict__)
    fast=module._segment_polygon_distance2;result={};evidence={}
    try:
        for name,fn in [('legacy',archive._segment_polygon_distance2),('batched',fast)]:
            module._segment_polygon_distance2=fn;times=[]
            for _ in range(7):
                started=time.perf_counter();kept,audit=f.filter(tagged,xy,yaw,pose,VehicleEnvelope(continuous_polygon_sweep=True))
                times.append((time.perf_counter()-started)*1000.)
            result[name]={'median_ms':float(np.median(times)),'p95_ms':float(np.percentile(times,95)),
                'kept_ids':[o['id']for o in kept],'reasons':[(o['id'],o['reason'])for o in audit['objects']]}
            evidence[name]=audit
    finally:module._segment_polygon_distance2=fast
    same=(result['legacy']['kept_ids']==result['batched']['kept_ids']and result['legacy']['reasons']==result['batched']['reasons'])
    report=dict(read_only_offline=True,exact_source_stamps_recovered=exact,source_stamps=wanted,
        pose=pose.tolist(),path_points=len(xy),objects=len(objects),same_keep_and_reason=same,
        recorded_live_filter_ms=e['offroad_comfort_filter']['processing_ms'],comparison=result,audits=evidence,
        scope='Paired function replay on saved inputs. Live timing and whole planner latency are not reproduced.')
    (v/'latency_comfort_filter_benchmark_20261101.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k]for k in ['exact_source_stamps_recovered','same_keep_and_reason','recorded_live_filter_ms','comparison']}))
    assert same,'Geometry classification differs from the archived implementation'


if __name__=='__main__':main()
