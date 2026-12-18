"""Read-only effective curvature/pose-reference identification from real ticks."""
import json,math
from pathlib import Path
import numpy as np
from parking_rl.geometry import wrap
from parking_rl.learning import write_json

source=Path('rear_parking/reports/coupled_current_active_01/live/events.jsonl')
events=[json.loads(l) for l in source.read_text().splitlines()]
ticks=[e for e in events if e['kind']=='tick']
rows=[];last=-1e20
for i,e in enumerate(ticks):
    t=e['monotonic_s']
    if t-last<.3:continue
    j=next((k for k in range(i+1,len(ticks)) if ticks[k]['monotonic_s']-t>=.5),None)
    if j is None:break
    end=ticks[j];dt=end['monotonic_s']-t
    if dt>.7:continue
    states=[r['observed']['training_state'] for r in ticks[i:j+1]]
    speeds=np.array([s['speed'] for s in states]);steers=np.array([s['steer'] for s in states])
    if abs(speeds.mean())<.08 or speeds.std()>.035 or abs(steers.mean())<.15 or steers.std()>.015:continue
    a=states[0];b=states[-1];dtheta=wrap(b['yaw']-a['yaw']);yaw=a['yaw']+dtheta/2
    rate=dtheta/dt
    if abs(rate)<.005:continue
    dx=(b['x']-a['x'])/dt;dy=(b['y']-a['y'])/dt
    forward=dx*math.cos(yaw)+dy*math.sin(yaw)
    lateral=-dx*math.sin(yaw)+dy*math.cos(yaw)
    rows.append(dict(time=t,dt=dt,forward=forward,lateral=lateral,yaw_rate=rate,
        reported_speed=float(speeds.mean()),steer=float(steers.mean()),
        effective_wheelbase=forward*math.tan(float(steers.mean()))/rate,
        pose_longitudinal_offset=lateral/rate))
    last=t
report=dict(source=str(source),segments=rows,commands_sent=False,
    interpretation='Effective curvature parameter and body-frame velocity offset, not independently certified physical dimensions')
if rows:
    for key in ('effective_wheelbase','pose_longitudinal_offset'):
        values=np.array([r[key] for r in rows]);report[key]=dict(quantiles=np.quantile(values,[.1,.5,.9]).tolist(),samples=len(values))
write_json('rear_parking/reports/coupled_kinematics_identification.json',report)
print({k:v for k,v in report.items() if k!='segments'})
