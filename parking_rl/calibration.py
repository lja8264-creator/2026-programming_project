"""Compare/fix model only from explicit rear-axle, signed-speed command records."""
import copy
import csv
import json
from pathlib import Path
import math
import numpy as np
from .model import State, Actuator, integrate
from .geometry import wrap


def compare(config, record, output, fit=False):
    """JSON {reference, signed_speed_verified, rows: [{time,x,y,yaw,speed,
    target_steer,target_speed,gear}]}. Command in row i applies until i+1.
    Measured steer is optional; never confuse a steering command with feedback.
    """
    data=json.loads(Path(record).read_text())
    if data.get('reference')!='rear_axle' or data.get('signed_speed_verified') is not True:
        raise ValueError('Need confirmed rear_axle reference and verified signed speed')
    rows=data['rows'];times=np.array([r['time'] for r in rows])
    if len(rows)<3 or not np.isfinite(times).all() or np.any(np.diff(times)<=0) or np.max(np.diff(times))>.5:
        raise ValueError('Need >=3 strictly increasing samples with gap <=0.5s')
    truth=np.array([[r[k] for k in ('x','y','yaw','speed')] for r in rows])
    if not np.isfinite(truth).all():raise ValueError('Nonfinite calibration samples')
    for r in rows:
        if r['gear'] not in (-1,1) or not all(math.isfinite(r[k]) for k in ('target_steer','target_speed')):
            raise ValueError('Invalid calibration command/gear')
        if 'steer' in r and not math.isfinite(r['steer']):raise ValueError('Invalid measured steering')
    def rollout(c):
        state=State(**{k:rows[0][k] for k in ('x','y','yaw','speed','gear')},steer=rows[0].get('steer',0.))
        actuator=Actuator(c);pred=[[*state.pose(),state.speed]];steers=[state.steer]
        for a,b in zip(rows,rows[1:]):
            interval=b['time']-a['time'];n=math.ceil(interval/.01);dt=interval/n
            for _ in range(n):
                speed,steer=actuator.update(state,a['target_steer'],a['target_speed'],dt)
                integrate(state,speed,steer,dt,c['wheelbase'])
            pred.append([*state.pose(),state.speed]);steers.append(state.steer)
        return np.asarray(pred),np.array(steers)
    def residual(c):
        pred,_=rollout(c);error=pred-truth;error[:,2]=np.array([wrap(v) for v in error[:,2]])
        return error
    original=copy.deepcopy(config['vehicle']);calibrated=copy.deepcopy(original)
    initial=residual(original);fit_note='comparison only'
    if fit:
        # Without informative turning/acceleration excitation this fit is unidentifiable.
        steer_commands=np.array([r['target_steer'] for r in rows]);speed_commands=np.array([r['target_speed'] for r in rows])
        if np.ptp(steer_commands)<.2 or np.ptp(speed_commands)<.5:
            raise ValueError('Insufficient steering/speed excitation for parameter fit')
        from scipy.optimize import least_squares
        # Keep measured geometry fixed. Do not hide steering mismatch in wheelbase.
        keys=['steer_tau','steer_rate','acceleration','deceleration','speed_gain']
        def loss(values):
            c=original|dict(zip(keys,values));error=residual(c).ravel()
            if all('steer' in r for r in rows):
                _,angles=rollout(c);error=np.r_[error,angles-[r['steer'] for r in rows]]
            return error
        result=least_squares(loss,[original[k] for k in keys],bounds=([.02,.1,.2,.3,.2],[1.,1.5,3.,4.,8.]),max_nfev=80,loss='soft_l1')
        calibrated.update(dict(zip(keys,map(float,result.x))))
        fit_note='fit candidate only; validate on a separate recording before adoption'
    final=residual(calibrated);_,steers=rollout(calibrated)
    report=dict(samples=len(rows),duration=float(times[-1]-times[0]),note=fit_note,
                original_rmse=np.sqrt(np.mean(initial**2,axis=0)).tolist(),
                candidate_rmse=np.sqrt(np.mean(final**2,axis=0)).tolist(),columns=['x_m','y_m','yaw_rad','speed_mps'],
                candidate_vehicle=calibrated,measured_steering_rmse=None,
                geometry_fixed=True,fitted_parameters=keys if fit else [],
                applied_to_training=False)
    if all('steer' in r for r in rows):report['measured_steering_rmse']=float(np.sqrt(np.mean((steers-[r['steer'] for r in rows])**2)))
    Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(report,indent=2))
    return report
