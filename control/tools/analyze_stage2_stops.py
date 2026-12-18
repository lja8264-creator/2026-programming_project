#!/usr/bin/env python3
"""Offline attribution of saved Stage 2 snapshots and source-stamp latency.

No ROS imports, publishers, simulator APIs, or input mutation. Snapshot topics
are asynchronous latest values: they must not be mistaken for trigger inputs.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re


def stamp_seconds(value):
    if not isinstance(value,dict):return None
    value=value.get('stamp',value)
    seconds=value.get('sec',0)+value.get('nanosec',0)/1e9
    return seconds if seconds>0 else None


def snapshot_report(path):
    saved=json.loads(Path(path).read_text());messages=saved['messages'];wall=saved['wall']
    decision=messages.get('decision',{});controller=messages.get('controller',{})
    candidates=decision.get('candidates',[])
    result=dict(file=str(path),wall=wall,mode=decision.get('execution_state'),
        global_path_safety=decision.get('global_path_safety'),
        candidate_colors=[item.get('state') for item in candidates],
        candidate_counts=dict(Counter(item.get('state','UNKNOWN') for item in candidates)),
        selected_index=decision.get('selected_index'),planner_reason=decision.get('execution_reason'),
        planner_target_speed_mps=decision.get('execution_target_speed_mps'),
        planner_processing_ms={key:decision.get(key) for key in
            ('processing_ms','execution_processing_ms','total_processing_ms')},
        planner_input_age_s=decision.get('obstacle_age_s'),
        planner_postcheck_input_age_s=decision.get('execution_obstacle_age_s'),
        execution=messages.get('execution'),controller=controller,
        safety={key:messages.get('safety',{}).get(key) for key in
            ('reason','input_valid','emergency','emergency_latched','sensor_age_s')},
        source_ages_at_snapshot_s={})
    for key in ('raw','objects','candidate','plan'):
        value=messages.get(key,{})
        stamp=stamp_seconds(value.get('header'));obstacle_stamp=stamp_seconds(value.get('obstacle_stamp'))
        result['source_ages_at_snapshot_s'][key]=dict(
            header_age_s=wall-stamp if stamp is not None else None,
            obstacle_age_s=wall-obstacle_stamp if obstacle_stamp is not None else None,
            valid=value.get('valid'),blocked=value.get('blocked'),status=value.get('status'))
    control=messages.get('control',{})
    result['control_command']={key:control.get(key) for key in
        ('active','stop','target_speed_mps','steering_tire_angle')}
    result['actual_speed_mps']=messages.get('state',{}).get('twist',{}).get('linear',{}).get('x')
    result['actual_brake_command']=None  # VehicleControl does not carry UDP brake.
    result['traffic_pedestrian_stopline_fsm_stop']=None  # No such recorded input.
    return result


def logged_stops(path):
    pattern=re.compile(r'\[(\d+\.\d+)\] \[([^]]+)\]: (Independent safety stop: |Driving stopped: )(.*)')
    rows=[]
    for line in Path(path).read_text().splitlines():
        match=pattern.search(line)
        if match:rows.append(dict(wall=float(match[1]),node=match[2],reason=match[4]))
    return rows


def metrics(values):
    ordered=sorted(float(value) for value in values if isinstance(value,(int,float)) and math.isfinite(value))
    if not ordered:return None
    def percentile(q):return ordered[int((len(ordered)-1)*q)]
    return dict(count=len(ordered),median=percentile(.5),p95=percentile(.95),max=ordered[-1])


def latency_report(path):
    timings=defaultdict(list);diagnostics=defaultdict(list);speeds=[]
    for line in Path(path).open():
        row=json.loads(line)
        if row.get('kind')!='receive':continue
        key=row.get('topic')
        for field in ('stamp_age_s','receive_gap_s'):
            if row.get(field) is not None:timings[key+'.'+field].append(row[field])
        for upstream,delay in row.get('matched_upstream_receive_delay_s',{}).items():
            timings[key+'.matched_'+upstream+'_delay_s'].append(delay)
        if key=='state' and row.get('speed_mps') is not None:speeds.append(row['speed_mps'])
        for item in row.get('diagnostics',[]):
            for field,value in item.get('values',{}).items():
                if field in ('processing_ms','publish_ms','decode_ms','deskew_ms','detection_ms','scene_processing_ms'):
                    diagnostics[item['name']+'.'+field].append(value)
    return dict(file=str(path),timings={key:metrics(values) for key,values in timings.items()},
                diagnostics={key:metrics(values) for key,values in diagnostics.items()},
                observed_speed_mps=metrics(speeds),
                caveat='Subscriber receive delays include scheduling. Exact original scan stamps are matched; no stage runtime is inferred from unmatched frames.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshots',nargs='*',type=Path,default=[])
    parser.add_argument('--log',type=Path)
    parser.add_argument('--latency',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=dict(read_only=True,offline=True,perception_modified=False,thresholds_modified=False,
        snapshot_timing_caveat='Each topic is its latest asynchronous received value, not necessarily the input used at the stop trigger.',
        snapshots=[snapshot_report(path) for path in args.snapshots],
        logged_stop_events=logged_stops(args.log) if args.log else [],
        latency=latency_report(args.latency) if args.latency else None)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(args.output)


if __name__=='__main__':main()
