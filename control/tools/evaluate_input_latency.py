#!/usr/bin/env python3
"""Evaluate measured input delivery without counting invalid heartbeats as fresh.

Offline JSONL analysis only. Never publishes, changes thresholds or commands a car.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import numpy as np


def evaluate(rows,target_p95_s=.2,warmup_s=2.,maximum_age_s=.3,maximum_gap_s=.3):
    samples={};seen={};last_valid={};last_elapsed={};gaps={};invalid=Counter();future=Counter();speeds=[];active=0;latest_speed=None;end_elapsed=0.
    for row in rows:
        end_elapsed=max(end_elapsed,float(row.get('elapsed_s',0.)))
        if row.get('kind')!='receive' or row.get('elapsed_s',0.)<warmup_s:continue
        topic=row.get('topic');status=row.get('status')
        if topic=='state':
            latest_speed=abs(row['speed_mps']) if row.get('status')==1 and isinstance(row.get('speed_mps'),(int,float)) else None
            if latest_speed is not None:speeds.append(latest_speed)
        if topic=='controller' and isinstance(status,dict) and status.get('active') is True and latest_speed is not None and latest_speed>.1:active+=1
        if row.get('valid') is False:
            invalid[topic+':'+str(status)]+=1;continue
        if row.get('valid') is not True:continue
        age=row.get('stamp_age_s');stamp=row.get('stamp_ns');received=row.get('receive_monotonic_s')
        if not isinstance(age,(int,float)) or not math.isfinite(age) or not stamp or age<0:
            future[topic]+=1;continue
        observed=seen.setdefault(topic,set())
        if stamp in observed:continue
        observed.add(stamp);samples.setdefault(topic,[]).append(age);last_elapsed[topic]=row['elapsed_s']
        if isinstance(received,(int,float)):
            if topic in last_valid:gaps.setdefault(topic,[]).append(received-last_valid[topic])
            last_valid[topic]=received
    def metrics(values):
        return dict(count=len(values),median_s=float(np.median(values)),p95_s=float(np.percentile(values,95)),
            p99_s=float(np.percentile(values,99)),maximum_s=max(values)) if values else None
    stats={topic:dict(age=metrics(values),receive_gap=metrics(gaps.get(topic,[]))) for topic,values in samples.items()}
    current=stats.get('current',{}).get('age');current_invalid=sum(n for k,n in invalid.items() if k.startswith('current:'))
    enough=current is not None and current['count']>=20
    gap=stats.get('current',{}).get('receive_gap')
    silence=end_elapsed-last_elapsed['current'] if 'current' in last_elapsed else None
    passed=bool(enough and current['p95_s']<=target_p95_s and current['maximum_s']<=maximum_age_s
        and gap and gap['maximum_s']<=maximum_gap_s and silence is not None and silence<=maximum_gap_s
        and current_invalid==0 and future['current']==0)
    return dict(target_p95_s=target_p95_s,maximum_age_target_s=maximum_age_s,maximum_gap_target_s=maximum_gap_s,
        final_current_silence_s=silence,delivery_target_passed=passed,minimum_current_samples=20,
        topics=stats,invalid_messages=dict(invalid),invalid_or_future_stamp=dict(future),
        motion_scope='active motion observed' if active and max(speeds,default=0.)>.1 else 'no active motion verified',
        maximum_observed_speed_mps=max(speeds,default=None),warmup_s=warmup_s,
        limitation='Arrival timing at one subscriber, original source stamps, first valid sample per scan only. A passed delivery target is not a driving or collision-avoidance certificate.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('recording',type=Path)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--target-p95-s',type=float,default=.2)
    parser.add_argument('--warmup-s',type=float,default=2.);args=parser.parse_args()
    if not math.isfinite(args.target_p95_s) or args.target_p95_s<=0 or not math.isfinite(args.warmup_s) or args.warmup_s<0:parser.error('Invalid target or warmup')
    result=evaluate((json.loads(line)for line in args.recording.open()),args.target_p95_s,args.warmup_s)
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k]for k in ['delivery_target_passed','motion_scope','invalid_messages','topics']}))
    # A shell/CI caller must not mistake a failed measurement for success.
    if not result['delivery_target_passed']:raise SystemExit(1)


if __name__=='__main__':main()
