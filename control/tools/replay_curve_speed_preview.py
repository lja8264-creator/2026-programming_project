#!/usr/bin/env python3
"""Read-only source-stamped curve-cap replay; no ROS initialization or commands."""
import json,sys
from pathlib import Path
import numpy as np
from morai_navigation.curve_speed_preview import curve_speed_preview
from replay_offroad_comfort_filter import stamp,yaw_from_quaternion

root=Path(__file__).resolve().parents[1];v=root/'verification';name='independent_full_live_20261102'
rows=[json.loads(l) for l in (v/(name+'.jsonl')).open()]
wanted=[];inputs={}
for t in [89.,91.,93.,95.,97.,98.]:
 r=min(rows,key=lambda r:abs(r['elapsed_s']-t));e=r['execution']
 wanted.append((r,e['checked_state_stamp_s'],e['source_generation_stamp_s']))
keys={('state',s) for _,s,_ in wanted}|{('candidate',c) for _,_,c in wanted}
for line in (v/(name+'_inputs.jsonl')).open():
 r=json.loads(line);kind=r['key']
 if kind in ('state','candidate'):
  key=(kind,stamp(r['data']))
  if key in keys:inputs[key]=r['data']
result=[]
for row,s,c in wanted:
 state=inputs[('state',s)];candidate=inputs[('candidate',c)];p=state['pose']['position']
 pose=[p['x'],p['y'],yaw_from_quaternion(state['pose']['orientation']),state['twist']['linear']['x']]
 xy=np.array([[p['pose']['position'][k] for k in ['x','y']] for p in candidate['poses']])
 audit=curve_speed_preview(xy,pose,50/3.6)
 result.append(dict(elapsed_s=row['elapsed_s'],state_stamp=s,candidate_stamp=c,recorded_speed_mps=pose[3],recorded_target_mps=row['controller']['active_target_speed_mps'],proposed=audit))
report=dict(read_only=True,exact_source_stamps=True,rows=result,scope='Independent cap on recorded geometry/state; no hypothetical plant response or emergency-free real run is claimed')
(v/'curve_preview_recorded_replay_20261102.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
