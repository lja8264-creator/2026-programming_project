"""Join accident candidate, executor, tracker, guarded command and measured wheel events in a ROS bag."""
import argparse
from bisect import bisect_left
from collections import Counter
import json
import math
from pathlib import Path

import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def ns(stamp):
    return stamp.sec*10**9 + stamp.nanosec


def to_sim(t, clocks):
    if t is None:
        return None
    i = bisect_left(clocks, (t, -1))
    if i < len(clocks) and clocks[i][0] == t:
        return clocks[i][1]
    if i == 0 or i == len(clocks):
        return None
    (a, x), (b, y) = clocks[i-1:i+1]
    if b-a > 250_000_000 or y < x or y-x > 1_000_000_000:
        return None
    return x + (t-a)*(y-x)//(b-a)


def report(uri):
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(uri), storage_id=''), rosbag2_py.ConverterOptions('', ''))
    types = {t.name:get_message(t.type) for t in reader.get_all_topics_and_types()}
    decision_ms, validation_ms, guarded_stops = [], [], Counter()
    proposals, outcomes, approvals, commands, guards, wheels, clocks = {}, {}, {}, [], {}, [], []
    sent = {}
    wheelbases = {}
    phases, reasons, holds = Counter(), Counter(), Counter()
    risks, unverified, candidates = Counter(), Counter(), Counter()
    aborted_for_actor = Counter()
    last_vehicle = None
    min_static_gap, min_follow_gap, max_speed = None, None, None
    while reader.has_next():
        topic, raw, recv = reader.read_next()
        m = deserialize_message(raw,types[topic])
        if topic == '/clock':
            clocks.append((recv,ns(m.clock)))
        elif topic == '/vehicle/state' and m.status==m.VALID:
            speed=abs(m.twist.linear.x)
            max_speed=speed if max_speed is None else max(max_speed,speed)
            last_vehicle = dict(x=m.pose.position.x, y=m.pose.position.y, speed_mps=speed)
        elif topic == '/safety/status':
            d=json.loads(m.data)
            if d.get('sent_stamp_s') and d.get('sent_curvature') is not None:
                sent[round(d['sent_stamp_s']*1e9)] = (d.get('sent_map_id'),d['sent_curvature'],d.get('sent_stop'))
            if d.get('emergency') or d.get('emergency_latched') or not d.get('input_valid'):
                guarded_stops[d.get('reason')]+=1
        elif topic == '/safety/safe_control_cmd':
            if m.active and not m.stop and m.target_speed_mps > 0:
                guards[(ns(m.header.stamp),m.map_id)] = m.steering_tire_angle
        elif topic == '/merge_advisor/local_candidates':
            d=json.loads(m.data)
            for c in d['candidates']:
                if 'candidate_id' in c:
                    candidates[c['assessment']]+=1
                    risk=c.get('motion_check') or {}
                    if c['assessment']=='BLOCKED' and 'obstacle_id' in risk:
                        risks[risk['obstacle_id']]+=1
                        if c.get('state') == 'ABORT_STOP':
                            aborted_for_actor[risk['obstacle_id']] += 1
                    unverified.update(c.get('unverified_ids',[]))
                key=(c.get('candidate_id'),c.get('t2_ns'))
                if c.get('t2_ns') and c['valid'] and c['selected']:
                    proposals[d['plan_stamp_ns']]=key
                    approvals[key]=(c['t1_ns'],c['t2_ns'])
        elif topic == '/planning/execution_status':
            d=json.loads(m.data)
            if d.get('processing_ms') is not None:validation_ms.append(d['processing_ms'])
            if d.get('active_path_valid') and d.get('source_generation_ns'):
                outcomes[d['result_ns']]=(d['source_generation_ns'],d['publish_ns'])
        elif topic == '/navigation/controller_status':
            d=json.loads(m.data)
            if not d['active']:holds[d.get('message')]+=1
            if d.get('command_trace'):commands.append(d['command_trace'])
        elif topic == '/vehicle/parking_telemetry':
            d=json.loads(m.data)
            if d.get('receipt_ns') and 'front_steer_angle_deg_raw' in d:
                if d.get('wheelbase_m'):
                    wheelbases[d['map_id']] = d['wheelbase_m']
                wheels.append((d['receipt_ns'],d['map_id'],d['front_steer_angle_deg_raw']))
        elif topic == '/merge_advisor/execution_status':
            d=json.loads(m.data)
            acc=d.get('accident_lane') or {}
            gap=acc.get('distance_m')
            if isinstance(gap,(int,float)) and gap>=0 and d['phase'] in ('APPROACH_ACCIDENT','WAIT_FOR_GAP'):
                min_static_gap=gap if min_static_gap is None else min(gap,min_static_gap)
            gap=(acc.get('passing_vehicle') or {}).get('gap_m')
            if isinstance(gap,(int,float)) and d['phase']=='LANE_CHANGE':
                min_follow_gap=gap if min_follow_gap is None else min(gap,min_follow_gap)
            if d.get('processing_ms') is not None:decision_ms.append(d['processing_ms'])
            phases[d['phase']]+=1
            reasons[d.get('reason')]+=1
    clocks.sort()
    wheels.sort()
    events={key:[a,b,None,None,None,None] for key,(a,b) in approvals.items()}
    for src,t3 in outcomes.values():
        key=proposals.get(src)
        if key and (events[key][2] is None or t3<events[key][2]):
            events[key][2]=t3
    first_publish={key:ts[2] for key,ts in events.items()}
    first_receipt={}
    first_guarded_motion={}
    accepted_by_time=[]
    ordered=sorted(commands,key=lambda c:c['stamp_ns'])
    for c in ordered:
        src,t3=outcomes.get(c['plan_ns'],(None,None))
        key=proposals.get(src)
        received=c['received_ns']
        if not key or received is None or received<t3:
            accepted_by_time.append(None)
            continue
        times=events[key]
        first_receipt.setdefault(key,received)
        if times[4] is None:
            if times[3] is None:times[2:4]=[t3,received]
            if c['active'] and not c['stop'] and c['target_mps']>0:
                # T3/T4/T5 must belong to the very same delivered LocalPlan.
                times[2:5]=[t3,received,c['stamp_ns']]
        applied=guards.get((c['stamp_ns'],c['map_id']))
        if applied is not None:
            first_guarded_motion.setdefault(key,c['stamp_ns'])
        accepted_by_time.append((key,applied) if applied is not None else None)

    # Use commands actually sent by the vehicle bridge. The next tracker
    # message may have requested a stop before the bridge consumed it.
    sent_times=sorted(sent)
    for c, guard in zip(ordered,accepted_by_time):
        if guard is None:continue
        key,steer=guard
        times=events[key]
        t=c['stamp_ns']
        if (times[5] is not None or times[4] is None or abs(math.degrees(steer)) < .5
                or t-first_guarded_motion[key] > 500_000_000):continue
        wb=wheelbases.get(c['map_id'])
        i=bisect_left(sent_times,t)
        if wb is None or i==0 or i==len(sent_times):continue
        def matches(stamp):
            map_id,curvature,stop=sent[stamp]
            return (not stop and map_id==c['map_id'] and
                    abs(math.degrees(math.atan(wb*curvature)-steer))<=.3)
        first=sent_times[i]
        if first-t>120_000_000 or not matches(first) or matches(sent_times[i-1]):continue
        at=bisect_left(wheels,(first,))
        if at<2:continue
        before,map_id,baseline=wheels[at-1]
        prev,previous_map,previous_angle=wheels[at-2]
        if (map_id!=c['map_id'] or previous_map!=map_id or first-prev>150_000_000
                or abs(baseline)>.3 or abs(baseline-previous_angle)>.15):continue
        last=first
        until=first+100_000_000
        for stamp in sent_times[i+1:]:
            if stamp>until or stamp-first>500_000_000:break
            if not matches(stamp):
                until=stamp
                break
            last=stamp
            until=last+100_000_000
        for measured,m,angle in wheels[at:]:
            if measured>=until or m!=map_id:break
            if abs(angle)-abs(baseline)>=.5 and abs(abs(angle)-abs(math.degrees(steer)))<=.5:
                times[5]=measured
                break
    rows=[]
    for (candidate,_),ts in events.items():
        sim=[to_sim(t,clocks) for t in ts]
        key=(candidate,ts[1])
        published=first_publish.get(key)
        rows.append(dict(candidate_id=candidate,first_publish_ns=published,first_received_ns=first_receipt.get(key),
            first_guarded_motion_command_ns=first_guarded_motion.get(key),
            approval_to_first_publish_ms=round((published-ts[1])/1e6,3) if published is not None else None,
            ros_host_ns=ts,ros_host_interval_ms=[round((b-a)/1e6,3) if a is not None and b is not None else None for a,b in zip(ts,ts[1:])],estimated_sim_ns=sim,
            simulation_interval_ms=[(b-a)/1e6 if a is not None and b is not None and b>=a else None for a,b in zip(sim,sim[1:])]))
    def distribution(values):
        values=sorted(values)
        return ({'count':len(values),'median':round(values[len(values)//2],2),
                 'p95':round(values[int((len(values)-1)*.95)],2)} if values else None)
    return dict(coordinator_ms=distribution(decision_ms),executor_ms=distribution(validation_ms),
                safety_holds=guarded_stops, clock_samples=len(clocks),phases=phases,decision_reasons=reasons,
                controller_holds=holds, candidate_frames=candidates, predicted_obstacle_ids=risks,
                aborted_for_predicted_actor=aborted_for_actor, unverified_traffic_ids=unverified,
                last_valid_vehicle=last_vehicle, minimum_approach_bumper_gap_m=min_static_gap,
                minimum_tracked_lead_gap_during_change_m=min_follow_gap, maximum_measured_speed_mps=max_speed,
                admissions=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag',type=Path)
    print(json.dumps(report(parser.parse_args().bag),indent=2,ensure_ascii=False))
