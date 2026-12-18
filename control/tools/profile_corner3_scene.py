#!/usr/bin/env python3
"""Read-only offline profile of a recorded corner; never connects to ROS.

Blocked outputs contain no geometry. In that case use the nearest earlier
same-route recorded nonempty world path, and disclose that proxy explicitly.
"""
import argparse,cProfile,hashlib,inspect,json,math,os,pstats,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from morai_common.occupancy import decode_occupancy,stamp_seconds
from morai_common.safety import VehicleEnvelope
from morai_navigation.guard_speed_preview import GuardPreviewSettings,guard_speed_preview
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.local_route_core import LocalRouteSelector
import morai_common.collision as collision_module
import morai_common.continuous_collision as continuous_module
import morai_common.safety as safety_module
import morai_navigation.guard_speed_preview as preview_module

ROOT=Path(__file__).resolve().parents[1]


def attrs(value):
    if isinstance(value,dict):return SimpleNamespace(**{k:attrs(v) for k,v in value.items()})
    if isinstance(value,list):return [attrs(v) for v in value]
    return value


def read_messages(path):
    data=json.loads(path.read_text())
    return data,data.get('messages',data.get('last_messages'))


def stamped(message):
    stamp=message['header']['stamp'];return stamp['sec']+stamp['nanosec']/1e9


def geometry_source(snapshot,messages):
    if messages.get('plan',{}).get('poses'):return snapshot,messages,False
    index=int(snapshot.stem.rsplit('_',1)[1])
    prefix=snapshot.stem.rsplit('_',1)[0]
    for i in range(index-1,-1,-1):
        candidate=snapshot.with_name(f'{prefix}_{i}.json')
        if not candidate.exists():continue
        _,prior=read_messages(candidate)
        if (prior.get('plan',{}).get('poses') and prior['route']['header']==messages['route']['header']):
            return candidate,prior,True
    raise ValueError('No recorded nonempty plan for this route; cannot profile invented geometry')


def profile_call(call,repeats):
    samples=[];result=None
    for _ in range(repeats):
        started=time.perf_counter();result=call();samples.append((time.perf_counter()-started)*1000.)
    profiler=cProfile.Profile();profiler.enable();call();profiler.disable()
    stats=pstats.Stats(profiler)
    top=[]
    for (file,line,function),(primitive,calls,self_s,total_s,callers) in sorted(stats.stats.items(),key=lambda item:item[1][3],reverse=True)[:24]:
        top.append(dict(file=file,line=line,function=function,calls=calls,primitive_calls=primitive,
            self_ms=self_s*1000.,cumulative_ms=total_s*1000.))
    return dict(elapsed_ms=samples,median_ms=float(np.median(samples)),min_ms=min(samples),max_ms=max(samples),
        profile_total_ms=stats.total_tt*1000.,profile_top=top),result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot',type=Path,default=ROOT/'verification/corner3_user_run_stop_29.json')
    parser.add_argument('--output',type=Path,default=ROOT/'verification/corner3_performance_scene.json')
    parser.add_argument('--repeats',type=int,default=5)
    args=parser.parse_args();data,messages=read_messages(args.snapshot)
    geometry_path,geometry_messages,proxy=geometry_source(args.snapshot,messages)
    poses=geometry_messages['plan']['poses']
    xy=np.array([[p['pose']['position'][k] for k in ('x','y')] for p in poses])
    q=np.array([[p['pose']['orientation'][k] for k in ('x','y','z','w')] for p in poses])
    yaw=np.unwrap(np.arctan2(2*(q[:,3]*q[:,2]+q[:,0]*q[:,1]),1-2*(q[:,1]**2+q[:,2]**2)))
    state=messages['state'];position=state['pose']['position'];quaternion=state['pose']['orientation']
    norm=math.sqrt(sum(quaternion[k]**2 for k in ('x','y','z','w')))
    a,b,c,d=[quaternion[k]/norm for k in ('x','y','z','w')]
    pose=np.array([position['x'],position['y'],math.atan2(2*(d*c+a*b),1-2*(b*b+c*c)),state['twist']['linear']['x']])
    nearest=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)));entry_distance=float(np.linalg.norm(xy[nearest]-pose[:2]))
    begin=max(0,nearest-1);xy=xy[begin:];yaw=yaw[begin:]
    entry_yaw_error=float(abs((yaw[min(1,len(yaw)-1)]-pose[2]+math.pi)%(2*math.pi)-math.pi))
    occupancy=attrs(messages['objects']);stamp=stamp_seconds(occupancy.header.stamp)
    recorded_age=float(data['wall']-stamp)
    # Use the recorded wall time only when its snapshot is fresh. Otherwise
    # decode at its original timestamp; no current wall-clock freshness claim.
    age=recorded_age if 0<=recorded_age<=.5 else 0.;now=stamp+age
    objects,_=decode_occupancy(occupancy,now,'mgeo_local',messages['route']['map_id'])
    cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    envelope=VehicleEnvelope(front=3.5,rear=1.2,half_width=1.05,continuous_polygon_sweep=True)
    settings=GuardPreviewSettings();saved=messages['decision'].get('guard_speed_preview',{})
    requested=float(saved.get('speed_limit_mps') or geometry_messages['plan']['target_speed_mps'])
    measured=saved.get('measured_curvature')
    reference=np.array([[p['pose']['position'][k] for k in ('x','y')] for p in messages['route']['poses']])
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),messages['route']['link_ids'])
    selector=LocalRouteSelector(reference,road,cfg)
    path=dict(xy=xy,yaw=yaw,global_follow=geometry_messages['plan']['status']=='FOLLOW_GLOBAL')
    classification_profile,classification=profile_call(lambda:inspect_candidates(pose,objects,cfg,reference,
        reference_source='GLOBAL_PATH'),args.repeats)
    validation_profile,validation=profile_call(lambda:selector.validate(path,pose,objects),args.repeats)
    preview_profile,preview=profile_call(lambda:guard_speed_preview(xy,yaw,pose,objects,envelope,requested,age,settings,
        measured_curvature=measured),args.repeats)
    static=[o for o in objects if np.linalg.norm(o.get('velocity',[0.,0.]))==0. and o.get('velocity_uncertainty',0.)==0. and o.get('turn_rate',0.)==0.]
    files={module.__name__:Path(inspect.getsourcefile(module)) for module in [collision_module,continuous_module,safety_module,preview_module]}
    raw_age=messages['decision']['classification_inputs']['raw']['age_at_classification_s']
    callback_s=messages['decision']['total_processing_ms']/1000.
    final_age=messages['decision'].get('execution_obstacle_age_s')
    report=dict(read_only_offline=True,production_modified=False,source_snapshot=str(args.snapshot),
        geometry_source=str(geometry_path),geometry_is_earlier_recorded_proxy=proxy,
        limitation='Latest blocked LocalPlan has zero poses. Earlier same-route world geometry is cropped at the latest recorded state. Its shape may differ from the latest planner connector; offline timings do not reconstruct the exact latest live callback.' if proxy else 'Independent topic snapshots are not guaranteed to have identical arrival times.',
        source_sha256={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in files.items()},
        load_average=list(os.getloadavg()),cpu_count=os.cpu_count(),
        source_geometry_age_s=float(data['wall']-read_messages(geometry_path)[0]['wall']),
        geometry_entry_distance_m=entry_distance,geometry_entry_yaw_error_rad=entry_yaw_error,
        path_point_count=len(xy),world_pose=pose.tolist(),requested_speed_mps=requested,measured_curvature=measured,
        snapshot_occupancy_age_s=recorded_age,offline_sensor_age_s=age,synthetic_record_time_s=now,
        object_count=len(objects),static_object_count=len(static),dynamic_or_uncertain_object_count=len(objects)-len(static),
        polygon_vertices_total=sum(len(o['polygon']) for o in objects),polygon_vertex_counts=[len(o['polygon']) for o in objects],
        recorded_timing={k:messages['decision'].get(k) for k in ['processing_ms','execution_processing_ms','total_processing_ms','execution_obstacle_age_s','obstacle_count']},
        recorded_guard_preview=saved,recorded_executor=messages.get('execution'),
        freshness_budget_evidence=dict(classification_raw_age_s=raw_age,recorded_callback_s=callback_s,
            expected_end_age_s=raw_age+callback_s,recorded_end_age_s=final_age,
            difference_s=None if final_age is None else final_age-raw_age-callback_s,
            obstacle_timeout_s=.5,note='Fresh classification input can expire while this recorded callback runs; this arithmetic does not relax any freshness limit.'),
        classification_profile=classification_profile,
        classification_result=dict(status=classification['status'],selected_index=classification['selected_index'],
            blocked_count=sum(p['obstacle_blocked'] for p in classification['paths'])),
        validation_result=validation,validation_profile=validation_profile,guard_preview_result=preview,guard_preview_profile=preview_profile)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(output=str(args.output),geometry_source=report['geometry_source'],proxy=proxy,
        objects=len(objects),vertices=report['polygon_vertices_total'],validation=validation,
        classification_median_ms=classification_profile['median_ms'],
        validation_median_ms=validation_profile['median_ms'],preview_median_ms=preview_profile['median_ms'],
        preview_arcs=preview['evaluated_arcs'],preview_reason=preview['reason'],load_average=report['load_average']),indent=2))


if __name__=='__main__':main()
