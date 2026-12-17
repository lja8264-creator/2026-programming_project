"""Fit speed/steer channels without pretending the pose origin is known."""
import argparse
import copy
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from .morai_probe_analysis import aligned_samples
from .env import load_config


def segments(record):
    samples=aligned_samples(record);parts=[]
    for row in samples:
        if row['command']['stop'] or row['phase'] in ('restore_drive','shutdown_stop'):continue
        if not parts or parts[-1][-1]['phase']!=row['phase'] or row['time']-parts[-1][-1]['time']>.2 or parts[-1][-1]['gear']!=row['gear']:
            parts.append([])
        parts[-1].append(row)
    return [p[::2] for p in parts if len(p)>=10]


def prediction(c,part):
    v=part[0]['speed'];s=part[0]['raw_steer'];values=[[v,s]]
    for a,b in zip(part,part[1:]):
        n=math.ceil((b['time']-a['time'])/.02);dt=(b['time']-a['time'])/n
        speed=a['command']['target_speed'];angle=a['command']['target_steer']
        if abs(speed)<c.get('speed_deadband_mps',0.):speed=0.
        for _ in range(n):
            rate=max(-c['steer_rate'],min(c['steer_rate'],(angle-s)/max(c['steer_tau'],dt)));s+=rate*dt
            limit=c['acceleration'] if speed*v>=0 and abs(speed)>abs(v) else c['deceleration']
            dv=max(-limit,min(limit,c['speed_gain']*(speed-v)))*dt
            if abs(dv)>abs(speed-v):dv=speed-v
            v+=dv
        values.append([v,s])
    return np.array(values)


def errors(c,parts):return np.concatenate([prediction(c,p)-np.array([[r['speed'],r['raw_steer']] for r in p]) for p in parts])


def run(config,train,validation,output):
    root=Path(output)
    if root.exists():raise ValueError('Use a new component fit output')
    root.mkdir(parents=True);original=copy.deepcopy(config['vehicle']);parts=segments(train);valid=segments(validation)
    if not parts or not valid:raise ValueError('Need actual train and separate validation measurements')
    keys=['steer_tau','steer_rate','acceleration','deceleration','speed_gain']
    def loss(values):return (errors(original|dict(zip(keys,values)),parts)/np.array([.7,.15])).ravel()
    fit=least_squares(loss,[original[k] for k in keys],bounds=([.005,.1,.1,.1,.1],[1.,8.,4.,6.,15.]),loss='soft_l1',max_nfev=80)
    candidate=original|dict(zip(keys,map(float,fit.x)))
    lower=np.array([.005,.1,.1,.1,.1]);upper=np.array([1.,8.,4.,6.,15.])
    at_bounds=[key for i,key in enumerate(keys) if min(fit.x[i]-lower[i],upper[i]-fit.x[i])<1e-4]
    result=dict(fit_scope='Component channels only; reset measured initial speed/steer at each phase. No position/gear fit.',
        steering_sign_assumption='Raw sign +1, supported by command/feedback and yaw-motion measurements',
        training_segments=len(parts),validation_segments=len(valid),fitted_parameters=dict(zip(keys,map(float,fit.x))),
        geometry_fixed=True,optimizer_success=bool(fit.success),columns=['speed_mps','front_steer_rad'],
        train_original_rmse=np.sqrt((errors(original,parts)**2).mean(0)).tolist(),
        train_candidate_rmse=np.sqrt((errors(candidate,parts)**2).mean(0)).tolist(),
        validation_original_rmse=np.sqrt((errors(original,valid)**2).mean(0)).tolist(),
        validation_candidate_rmse=np.sqrt((errors(candidate,valid)**2).mean(0)).tolist(),
        candidate_vehicle=candidate,adopted=False,parameters_at_bounds=at_bounds,
        limitation='First-order speed follower cannot represent measured overshoot; phasewise initializations hide accumulated trajectory error. Pose reference unresolved.')
    (root/'report.json').write_text(json.dumps(result,indent=2));return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--train',required=True);p.add_argument('--validation',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(json.dumps(run(load_config(a.config),a.train,a.validation,a.output),indent=2))


if __name__=='__main__':main()
