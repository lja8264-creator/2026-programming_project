"""Separate kinematic heading offset from pose-origin offset using steady turns.

These are motion-consistency candidates. Steering slip or body-frame alignment
can mimic heading offset; this does NOT certify the simulator's physical origin.
"""
import argparse
import bisect
from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np
from .morai_probe_analysis import aligned_samples,wrap


def windows(samples):
    groups=defaultdict(list)
    for row in samples:groups[row['phase']].append(row)
    result=[]
    for phase,part in groups.items():
        times=[r['time'] for r in part];next_time=times[0]+1.5
        for a in part:
            if a['time']<next_time:continue
            j=bisect.bisect_left(times,a['time']+1.)
            if j>=len(part):break
            b=part[j];v=(a['speed']+b['speed'])/2;theta=wrap(b['yaw']-a['yaw'])
            if (abs(v)<.15 or abs(b['speed']-a['speed'])>.02
                or abs(b['raw_steer']-a['raw_steer'])>.005):continue
            dx=b['x']-a['x'];dy=b['y']-a['y'];middle=a['yaw']+theta/2
            forward=dx*math.cos(middle)+dy*math.sin(middle);lateral=-dx*math.sin(middle)+dy*math.cos(middle)
            row=dict(phase=phase,start=a['time'],end=b['time'],forward=forward,lateral=lateral,turn_chord=2*math.sin(theta/2),yaw_change=theta)
            if abs(theta)>.008:row['kind']='turn'
            elif abs(a['raw_steer'])<.01:
                row['kind']='straight';row['heading_minus_motion_rad']=wrap(middle-math.atan2(dy*math.copysign(1,v),dx*math.copysign(1,v)))
            else:continue
            result.append(row);next_time=b['time']
    return result


def estimate(rows):
    turns=[r for r in rows if r['kind']=='turn']
    a=np.array([[r['turn_chord'],r['forward']] for r in turns]);y=np.array([r['lateral'] for r in turns])
    if len(turns)<3 or np.linalg.matrix_rank(a)<2:raise ValueError('Need independent steady turns with distinct signed curvatures')
    coeff=np.linalg.lstsq(a,y,rcond=None)[0];bias=math.atan(-coeff[1]);offset=coeff[0]*math.cos(bias)
    return dict(heading_minus_motion_rad=float(bias),offset_forward_of_rear_axle_m=float(offset),
        coefficients=coeff.tolist(),windows=len(turns),condition_number=float(np.linalg.cond(a)),
        lateral_residual_rmse_m=float(np.sqrt(np.mean((a@coeff-y)**2))))


def validation_error(candidate,rows):
    turns=[r for r in rows if r['kind']=='turn'];coef=np.asarray(candidate['coefficients'])
    error=[np.array([r['turn_chord'],r['forward']])@coef-r['lateral'] for r in turns]
    return float(np.sqrt(np.mean(np.square(error))))


def diagnostic_trajectory(samples,bias=0.,offset=0.):
    p=np.array([samples[0]['x'],samples[0]['y']],float);pred=[p.copy()];initial=samples[0]['yaw']-bias
    rear=p-offset*np.array([math.cos(initial),math.sin(initial)])
    for a,b in zip(samples,samples[1:]):
        theta=a['yaw']+wrap(b['yaw']-a['yaw'])/2-bias;ds=(a['speed']+b['speed'])/2*(b['time']-a['time'])
        rear+=ds*np.array([math.cos(theta),math.sin(theta)])
        heading=b['yaw']-bias;p=rear+offset*np.array([math.cos(heading),math.sin(heading)]);pred.append(p.copy())
    error=np.asarray(pred)-np.array([[r['x'],r['y']] for r in samples])
    return dict(position_rmse_m=float(np.sqrt(np.mean(np.sum(error**2,axis=1)))),final_error_m=float(np.linalg.norm(error[-1])))


def run(train,validation,output):
    a=aligned_samples(train);b=aligned_samples(validation);wa=windows(a);wb=windows(b)
    candidate=estimate(wa);independent=estimate(wb)
    report=dict(scope='Low-speed kinematic consistency; NOT physical axle-origin certification',train_candidate=candidate,
        independent_validation_estimate=independent,validation_lateral_rmse_m=validation_error(candidate,wb),
        straight_validation_heading_offsets_deg=[math.degrees(r['heading_minus_motion_rad']) for r in wb if r['kind']=='straight'],
        validation_trajectory_original=diagnostic_trajectory(b),
        validation_trajectory_candidate=diagnostic_trajectory(b,candidate['heading_minus_motion_rad'],candidate['offset_forward_of_rear_axle_m']),
        trajectory_caveat='Measured speed AND measured yaw supplied at every frame; NOT an open-loop vehicle-model or parking-policy evaluation',
        train_windows=wa,validation_windows=wb,pose_reference_confirmed=False,applied_to_ros=False,
        limitation='A heading-to-motion offset may include tyre slip or frame alignment. Need independent physical body/axle reference before changing ROS TF or collision geometry.')
    Path(output).parent.mkdir(parents=True,exist_ok=True);Path(output).write_text(json.dumps(report,indent=2));return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',required=True);p.add_argument('--validation',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    report=run(a.train,a.validation,a.output);print(json.dumps({k:v for k,v in report.items() if not k.endswith('_windows')},indent=2))


if __name__=='__main__':main()
