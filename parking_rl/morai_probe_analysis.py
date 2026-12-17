"""Measured probe diagnostics. No parameter adoption or axle-origin assumptions."""
import argparse
import bisect
import json
import math
from pathlib import Path
import numpy as np


def wrap(x):return (x+math.pi)%(2*math.pi)-math.pi


def aligned_samples(record):
    events=[json.loads(l) for l in Path(record).open()];commands=[e for e in events if e['kind']=='command'];states=[e for e in events if e['kind']=='state'];telemetry=[e for e in events if e['kind']=='telemetry']
    ct=[e['host_ros_ns']/1e9 for e in commands];tt=[e['data']['stamp_sec'] for e in telemetry];samples=[]
    for e in states:
        d=e['data'];t=d['header']['stamp']['sec']+d['header']['stamp']['nanosec']/1e9
        if d.get('status')!=1 or samples and t<=samples[-1]['time']:continue
        ci=bisect.bisect_right(ct,t)-1;ti=bisect.bisect_left(tt,t)
        candidates=[i for i in (ti-1,ti) if 0<=i<len(tt)]
        if ci<0 or not candidates:continue
        ti=min(candidates,key=lambda i:abs(tt[i]-t))
        if abs(tt[ti]-t)>.04:continue
        p=d['pose']['position'];q=d['pose']['orientation'];yaw=math.atan2(2*(q['w']*q['z']+q['x']*q['y']),1-2*(q['y']**2+q['z']**2))
        tel=telemetry[ti]['data'];cmd=commands[ci]['data']
        samples.append(dict(time=t,x=p['x'],y=p['y'],yaw=yaw,speed=d['twist']['linear']['x'],
            raw_steer=math.radians(tel['front_steer_angle_deg_raw']),gear=tel['gear'],command=cmd,phase=e['phase']))
    return samples


def analyse(record,output):
    samples=aligned_samples(record);times=[s['time'] for s in samples]
    phases={}
    for name in dict.fromkeys(s['phase'] for s in samples):
        part=[s for s in samples if s['phase']==name]
        phases[name]=dict(samples=len(part),speed_range=[min(s['speed'] for s in part),max(s['speed'] for s in part)],
            raw_steer_range_deg=np.degrees([min(s['raw_steer'] for s in part),max(s['raw_steer'] for s in part)]).tolist())
    turning=[];offset=[];speed_checks=[]
    for i,a in enumerate(samples):
        j=bisect.bisect_left(times,a['time']+.6)
        if j>=len(samples):continue
        b=samples[j];dt=b['time']-a['time'];v=(a['speed']+b['speed'])/2;theta=wrap(b['yaw']-a['yaw']);delta=(a['raw_steer']+b['raw_steer'])/2
        if dt>.8 or a['phase']!=b['phase'] or abs(v)<.15:continue
        middle=a['yaw']+theta/2;dx=b['x']-a['x'];dy=b['y']-a['y'];forward=dx*math.cos(middle)+dy*math.sin(middle)
        speed_checks.append(forward*v>0)
        predicted=v*math.tan(delta)/2.7*dt
        if abs(predicted)>.003 and abs(theta)>.003 and abs(a['raw_steer']-b['raw_steer'])<.015:
            turning.append(theta/predicted)
            lateral=-dx*math.sin(middle)+dy*math.cos(middle);offset.append(lateral/theta)
    def stats(values):
        return dict(n=len(values),median=float(np.median(values)),p10=float(np.percentile(values,10)),p90=float(np.percentile(values,90))) if values else None
    stationary=[s for s in samples if s['phase'] in ('steer_positive','steer_negative')]
    final_angles={}
    for name in ['steer_positive','steer_negative']:
        part=[s for s in stationary if s['phase']==name]
        if part:
            tail=[s for s in part if s['time']>=part[-1]['time']-.4]
            final_angles[name]=dict(command_rad=tail[-1]['command']['target_steer'],measured_raw_rad=float(np.median([s['raw_steer'] for s in tail])))
    result=dict(samples=len(samples),phases=phases,stationary_steering=final_angles,
        yaw_response_to_raw_front_steer_ratio=stats(turning),pose_forward_offset_from_rear_axle_candidate_m=stats(offset),
        measured_speed_sign_agreement=sum(speed_checks)/len(speed_checks) if speed_checks else None,
        speed_sign_windows=len(speed_checks),pose_reference_confirmed=False,parameters_applied=False,
        note='Offset and steering sign are low-speed kinematic hypotheses; use independent turns and a separate recording before adoption.')
    Path(output).write_text(json.dumps(result,indent=2,allow_nan=False));return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('record');p.add_argument('--output',required=True);a=p.parse_args()
    print(json.dumps(analyse(a.record,a.output),indent=2))


if __name__=='__main__':main()
