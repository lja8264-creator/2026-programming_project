#!/usr/bin/env python3
"""Source-stamped recorded speed/path audit. No ROS initialization or output."""
import argparse,json
from pathlib import Path
import numpy as np
from replay_offroad_comfort_filter import stamp,yaw_from_quaternion,decode_json_occupancy
from morai_navigation.speed_profile import local_speed_limit

ROOT=Path(__file__).resolve().parents[1]


def geometry_limit(xy,pose,radius=1.5):
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    lo=np.maximum(0,arc-radius);hi=np.minimum(arc[-1],arc+radius)
    d=np.c_[np.interp(hi,arc,xy[:,0])-np.interp(lo,arc,xy[:,0]),np.interp(hi,arc,xy[:,1])-np.interp(lo,arc,xy[:,1])]
    heading=np.unwrap(np.arctan2(d[:,1],d[:,0]));curvature=np.abs(np.gradient(heading,arc))
    speed=np.minimum(50/3.6,np.sqrt(1.5/np.maximum(curvature,1e-6)))
    bounds=np.sqrt(speed**2+2*np.maximum(0,arc-3.5));i=int(np.argmin(bounds))
    return dict(entry_limit_mps=float(min(50/3.6,bounds[i])),limiting_curvature=float(curvature[i]),
        limiting_station_m=float(arc[i]),limiting_xy=xy[i].tolist(),local_curve_limit_mps=float(speed[i]))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mission',default='independent_full_live_20261102');ap.add_argument('--times',nargs='+',type=float,default=[24,26,28,49,60,64,94,98]);args=ap.parse_args()
    v=ROOT/'verification';rows=[json.loads(l) for l in (v/(args.mission+'.jsonl')).open()]
    selected=[min(rows,key=lambda r:abs(r['elapsed_s']-t)) for t in args.times];wanted=set()
    for r in selected:
        e=r.get('execution')or{}
        for key,field in [('state','checked_state_stamp_s'),('objects','checked_obstacle_stamp_s'),('candidate','source_generation_stamp_s')]:
            if e.get(field):wanted.add((key,e[field]))
    found={}
    for line in (v/(args.mission+'_inputs.jsonl')).open():
        a=json.loads(line)
        if a['key'] in ('state','objects','candidate'):
            key=(a['key'],stamp(a['data']))
            if key in wanted:found[key]=a['data']
    result=json.loads((v/(args.mission+'_result.json')).read_text());route=result['last_messages']['route'];scenes=[]
    for r in selected:
        e=r.get('execution')or{};keys=[('state',e.get('checked_state_stamp_s')),('objects',e.get('checked_obstacle_stamp_s')),('candidate',e.get('source_generation_stamp_s'))]
        if not all(k in found for k in keys):
            scenes.append(dict(elapsed_s=r['elapsed_s'],exact_inputs_available=False));continue
        state,objects,candidate=[found[k] for k in keys];p=state['pose']['position'];pose=np.array([p['x'],p['y'],yaw_from_quaternion(state['pose']['orientation']),state['twist']['linear']['x']])
        xy=np.array([[p['pose']['position'][k] for k in ['x','y']]for p in candidate['poses']]);i=max(0,int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)))-1);xy=xy[i:]
        scene=dict(elapsed_s=r['elapsed_s'],exact_inputs_available=True,pose=pose.tolist(),state=state,objects=objects,candidate=candidate,execution=e,controller=r['controller'],safety=r['safety'],selection=r.get('selection'),geometric_speed_limit=geometry_limit(xy,pose))
        scenes.append(scene)
    output=dict(read_only=True,mission=args.mission,route=route,scenes=scenes)
    dest=v/(args.mission+'_constraint_audit.json');dest.write_text(json.dumps(output))
    print(json.dumps({'output':str(dest),'scenes':[dict(elapsed_s=s['elapsed_s'],exact=s['exact_inputs_available'],pose=s.get('pose'),geometry=s.get('geometric_speed_limit')) for s in scenes]},indent=2))

if __name__=='__main__':main()
