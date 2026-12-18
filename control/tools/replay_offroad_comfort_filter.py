#!/usr/bin/env python3
"""Replay one recorded comfort-limit scene without ROS or vehicle commands.

The recorded incident is retained as a negative case: its limiter touches the
physical road and has no matching explicit mapped wall. A filter must not
claim it can remove that obstacle. The hard guardian always receives all data.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def stamp(message):
    value=message['header']['stamp']
    return value['sec']+value['nanosec']/1e9


def yaw_from_quaternion(value):
    x,y,z,w=(value[k] for k in ('x','y','z','w'))
    return math.atan2(2*(w*z+x*y),w*w+x*x-y*y-z*z)


def decode_json_occupancy(message,now):
    """Reproduce canonical decoding geometry using saved JSON, without ROS."""
    age=now-stamp(message)
    assert message['valid'] and 0<=age<=.5
    result=[]
    for item in message['objects']:
        p=item['pose']['position'];yaw=yaw_from_quaternion(item['pose']['orientation'])
        velocity=np.array([item['velocity']['x'],item['velocity']['y']]) if item['motion_verified'] else np.zeros(2)
        polygon=np.array([[p['x'],p['y']] for p in item['occupied_footprint']],float)+velocity*age
        c,s=math.cos(yaw),math.sin(yaw);axes=np.array([[c,-s],[s,c]])
        projected=polygon@axes;lo=projected.min(axis=0);hi=projected.max(axis=0)
        rate=item['velocity_uncertainty_mps'];turn=item['turn_rate_rps']
        seen=item['last_observed_stamp'];seen=seen['sec']+seen['nanosec']/1e9
        result.append(dict(id=item['id'],source_id=item['source_id'],
            center=np.r_[((lo+hi)/2)@axes.T,p['z']],size=np.r_[hi-lo,item['size']['z']],yaw=yaw,
            polygon=polygon,velocity=velocity,velocity_uncertainty=rate,turn_rate=turn,
            extra_padding=age*(rate+abs(turn)*float(np.linalg.norm(hi-lo))/2),
            partial=item['partial_observation'],surface_only=item['surface_only'],last_observed=seen))
    return result


def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def json_text(value,compact=False):
    return json.dumps(value,default=serial,allow_nan=False,indent=None if compact else 2,
        separators=(',',':') if compact else None)


def load_scene(audit_path,inputs_path,trace_path):
    audit=json.loads(audit_path.read_text());provenance=audit['provenance'];wanted={
        'state':provenance['state_stamp'],'objects':provenance['obstacle_stamp'],
        'candidate':provenance['candidate_stamp']}
    found={}
    for line in inputs_path.open():
        row=json.loads(line);key=row['key']
        if key in wanted and stamp(row['data'])==wanted[key]:found[key]=row['data']
    assert found.keys()==wanted.keys(),'Exact source-stamped input missing; refusing approximate scene'
    snapshot=None
    for line in trace_path.open():
        row=json.loads(line)
        if row['elapsed_s']==provenance['elapsed_s']:snapshot=row;break
    assert snapshot is not None,'Exact execution snapshot missing'
    execution=snapshot['execution'];checked=provenance['state_stamp']+execution['checked_state_age_s']
    objects=decode_json_occupancy(found['objects'],checked)
    state=found['state'];position=state['pose']['position']
    pose=np.array([position['x'],position['y'],yaw_from_quaternion(state['pose']['orientation']),state['twist']['linear']['x']])
    assert np.allclose(pose,audit['pose'],rtol=0,atol=1e-12)
    candidate=found['candidate'];xy=np.array([[p['pose']['position']['x'],p['pose']['position']['y']] for p in candidate['poses']])
    yaw=np.unwrap(np.array([yaw_from_quaternion(p['pose']['orientation']) for p in candidate['poses']]))
    # The fast executor trims its candidate behind the refreshed vehicle pose.
    nearest=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)));begin=max(0,nearest-1)
    xy,yaw=xy[begin:],yaw[begin:]
    limiter=next(o for o in objects if o['source_id']==audit['limiting_object']['source_id'])
    assert np.array_equal(limiter['polygon'],np.array(audit['limiting_object']['polygon']))
    return audit,execution,checked,objects,pose,xy,yaw,limiter


def body_polygon(pose,envelope):
    local=np.array([[envelope.front,envelope.half_width],[envelope.front,-envelope.half_width],
        [-envelope.rear,-envelope.half_width],[-envelope.rear,envelope.half_width]])
    c,s=math.cos(pose[2]),math.sin(pose[2])
    return local@np.array([[c,s],[-s,c]])+pose[:2]


def plot_scene(output,rows,objects,filtered,xy,pose,envelope,limiter,curvature,before,after):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon,Circle
    from matplotlib.lines import Line2D
    # Zoom to the first 15m; the complete source-stamped curve is in fixture.
    allxy=np.vstack([xy[:61],limiter['polygon'],body_polygon(pose,envelope)])
    lo=allxy.min(axis=0)-5.;hi=allxy.max(axis=0)+5.
    fig,axes=plt.subplots(1,2,figsize=(13,7),constrained_layout=True)
    for ax,scene,label,cap in [(axes[0],objects,'Original comfort input',before),(axes[1],filtered,'Filtered comfort input',after)]:
        for row in rows:
            if row.get('lazy_init'):continue
            points=np.asarray(row.get('points',[]),float)
            if points.ndim!=2 or len(points)<2:continue
            width=max(float(row.get('width_start') or 3.5),float(row.get('width_end') or 3.5))/2
            for a,b in zip(points[:-1,:2],points[1:,:2]):
                if np.any(np.maximum(a,b)+width<lo) or np.any(np.minimum(a,b)-width>hi):continue
                v=b-a;length=np.linalg.norm(v)
                if length<=1e-9:continue
                normal=np.array([-v[1],v[0]])/length*width
                ax.add_patch(Polygon([a+normal,b+normal,b-normal,a-normal],facecolor='#e6e6e6',edgecolor='none',zorder=0))
                for p in (a,b):ax.add_patch(Circle(p,width,facecolor='#e6e6e6',edgecolor='none',zorder=0))
        for obj in scene:
            polygon=obj.get('polygon')
            if polygon is None:continue
            important=obj['source_id']==limiter['source_id']
            ax.add_patch(Polygon(polygon,facecolor='#ef7777' if important else '#999999',
                edgecolor='#a71919' if important else '#666666',alpha=.8 if important else .35,zorder=2))
        ax.plot(xy[:,0],xy[:,1],color='#16833b',lw=2.3,zorder=3)
        arc=np.linspace(0,9,100);k=curvature
        local=np.c_[np.sin(k*arc)/k,(1-np.cos(k*arc))/k] if abs(k)>1e-9 else np.c_[arc,np.zeros(len(arc))]
        c,s=math.cos(pose[2]),math.sin(pose[2]);curve=local@np.array([[c,s],[-s,c]])+pose[:2]
        ax.plot(curve[:,0],curve[:,1],'--',color='#c88300',lw=1.8,zorder=3)
        ax.add_patch(Polygon(body_polygon(pose,envelope),facecolor='#5d9de2',edgecolor='#12508e',zorder=4))
        ax.annotate('Retained limiter #1\nroad overlap: 0.030 m',xy=limiter['center'][:2],xytext=(lo[0]+.5,limiter['center'][1]-6),
            fontsize=9,arrowprops=dict(arrowstyle='->',color='#a71919'),color='#a71919')
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),xlabel='Map X (m)',ylabel='Map Y (m)',
            title=f'{label}: {len(scene)} objects\nNominal cap {cap:.6f} m/s')
        ax.set_aspect('equal');ax.grid(alpha=.2)
    handles=[Line2D([],[],color='#ccc',lw=8,label='All physical map road capsules'),
        Line2D([],[],color='#16833b',lw=2,label='Validated candidate path'),
        Line2D([],[],color='#c88300',ls='--',label='Measured-curvature forecast'),
        Line2D([],[],color='#a71919',lw=5,label='Recorded wall footprint'),
        Line2D([],[],color='#5d9de2',lw=5,label='Current vehicle body')]
    fig.legend(handles=handles,fontsize=9,loc='lower center',bbox_to_anchor=(.5,-.12),ncol=3)
    fig.suptitle('Recorded scene: NOT FIXED by off-road comfort exclusion\nWall intersects mapped road; hard guardian retains all original objects',fontsize=12)
    fig.savefig(output,dpi=160,bbox_inches='tight');plt.close(fig)


def synthetic_positive(filter_class,nominal,guardian,envelope):
    """Separately labeled example, never substituted for the recorded case."""
    rows=[dict(idx='synthetic_road',points=[[-10.,0.],[40.,0.]],width_start=3.5,width_end=3.5)]
    structures=[dict(idx='synthetic_barrier',name='concrete_barrier',points=[[-10.,6.],[40.,6.]],width=2.)]
    obj=dict(id=1,source_id=1,center=np.array([10.,6.,1.]),size=np.array([2.,.5,2.]),yaw=0.,
        polygon=np.array([[9.,5.75],[11.,5.75],[11.,6.25],[9.,6.25]]),velocity=np.zeros(2),
        velocity_uncertainty=0.,turn_rate=0.,extra_padding=0.,partial=False,surface_only=False)
    xy=np.c_[np.arange(0.,21.),np.zeros(21)];yaw=np.zeros(21);pose=np.array([0.,0.,0.,3.])
    kept,audit=filter_class(rows,structures,.25).filter([obj],xy,yaw,pose,envelope)
    before=nominal(pose,[obj],envelope,30/3.6,.1,.5)
    after=nominal(pose,kept,envelope,30/3.6,.1,.5)
    hard_before=guardian(pose,[obj],envelope,30/3.6,.1,.5)
    hard_after=guardian(pose,[obj],envelope,30/3.6,.1,.5)
    assert audit['excluded_count']==1 and not kept
    assert after['target_speed_mps']>before['target_speed_mps'] and hard_before==hard_after
    return dict(label='SYNTHETIC_POSITIVE_ONLY',real_recorded_morai_inputs=False,filter_audit=audit,
        nominal_before=before,nominal_after=after,hard_before=hard_before,hard_after=hard_after,
        hard_input_policy='IDENTICAL_ORIGINAL_ALL_OBJECTS',
        limitations='Invented road/wall/path example demonstrates exclusion semantics only; it does not fix or validate the recorded scene.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,default=ROOT/'verification/road_wall_readonly_audit_20261101.json')
    parser.add_argument('--inputs',type=Path,default=ROOT/'verification/corner_acceleration_response2_20261101_inputs.jsonl')
    parser.add_argument('--trace',type=Path,default=ROOT/'verification/corner_acceleration_response2_20261101.jsonl')
    parser.add_argument('--map-directory',type=Path,default=ROOT/'src/morai_navigation/maps/katri')
    parser.add_argument('--output-prefix',type=Path,default=ROOT/'verification/offroad_comfort_replay_20261101')
    args=parser.parse_args()
    # Pure project helpers only: never initialize ROS, alter the environment,
    # open a socket, or send vehicle commands from this offline replay.
    sys.path[:0]=[str(ROOT/'src/morai_navigation'),str(ROOT/'src/morai_common')]
    from morai_navigation.offroad_comfort_filter import OffroadComfortFilter
    from morai_navigation.nominal_speed_governor import nominal_speed_ceiling
    from morai_common.safety import VehicleEnvelope,braking_envelope
    from morai_common.collision import trajectory_collides,collides
    audit,execution,checked,objects,pose,xy,yaw,limiter=load_scene(args.audit,args.inputs,args.trace)
    rows=json.loads((args.map_directory/'link_set.json').read_text())
    structures=json.loads((args.map_directory/'object_set.json').read_text())
    envelope=VehicleEnvelope(continuous_polygon_sweep=True)
    requested=execution['nominal_guard']['before_mps'];age=checked-audit['provenance']['obstacle_stamp']
    original=json_text(objects,compact=True)
    kept,filter_audit=OffroadComfortFilter(rows,structures,map_margin_m=.25).filter(objects,xy,yaw,pose,envelope)
    assert json_text(objects,compact=True)==original,'Filter mutated original hard-guardian objects'
    assert any(o['source_id']==limiter['source_id'] for o in kept),'Recorded road-overlap limiter must be retained'
    nominal_args=dict(reaction=.35,planning_deceleration=1.,clearance=1.5)
    before=nominal_speed_ceiling(pose,objects,envelope,requested,audit['curvature'],.5,**nominal_args)
    after=nominal_speed_ceiling(pose,kept,envelope,requested,audit['curvature'],.5,**nominal_args)
    assert before['target_speed_mps']==audit['nominal']['target_speed_mps']
    assert after['target_speed_mps']==before['target_speed_mps'],'Unexpected actual-case comfort change'
    hard_before=braking_envelope(pose,objects,envelope,requested,audit['curvature'],age)
    hard_after=braking_envelope(pose,objects,envelope,requested,audit['curvature'],age)
    assert hard_after==hard_before
    actual_path_collision=trajectory_collides(xy,yaw,objects,envelope,pose[3])
    current_body_collision=collides(pose[None,:2],pose[None,2],objects,envelope)
    assert actual_path_collision==audit['actual_fullbody_path_collision']
    assert current_body_collision==audit['currentbody_collision']
    args.output_prefix.parent.mkdir(parents=True,exist_ok=True)
    fixture=args.output_prefix.with_name(args.output_prefix.name+'_fixture.json')
    fixture.write_text(json_text(dict(label='RECORDED_NEGATIVE_CASE',provenance=audit['provenance'],
        pose=pose,curvature=audit['curvature'],requested_mps=requested,vehicle_envelope=asdict(envelope),
        xy=xy,yaw=yaw,limiting_object=limiter),compact=True)+'\n')
    report=dict(label='RECORDED_NOT_FIXED',real_recorded_morai_inputs=True,real_morai_retest=False,
        provenance=audit['provenance'],all_map_link_count=len(rows),all_structure_count=len(structures),
        input_object_count=len(objects),filtered_object_count=len(kept),filter_audit=filter_audit,
        road_gap_evidence=dict(unbuffered_nearest_lane_tube_gap_m=audit['all_map_nearest_lane_tube_gaps'][0]['gap_m'],
            note='Filter road_clearance_m is its first buffered overlapping-segment witness, not the global minimum or the unbuffered physical-road gap.'),
        nominal_before=before,nominal_after=after,hard_before=hard_before,hard_after=hard_after,
        synthetic_positive=synthetic_positive(OffroadComfortFilter,nominal_speed_ceiling,braking_envelope,envelope),
        hard_input_policy='IDENTICAL_ORIGINAL_ALL_OBJECTS',original_objects_mutated=False,
        actual_fullbody_path_collision=bool(actual_path_collision),currentbody_collision=bool(current_body_collision),
        input_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.audit,args.inputs,args.trace,
            args.map_directory/'link_set.json',args.map_directory/'object_set.json']},
        implementation_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),
            ROOT/'src/morai_navigation/morai_navigation/offroad_comfort_filter.py']},
        conclusion='Recorded limiter overlaps a mapped physical road by about 3cm and lacks a matching mapped wall. Conservative filtering retains it; this change does not improve this recorded speed limit.',
        limitations=['Offline recorded replay only; no actual MORAI rerun.','Hard guardian comparison explicitly retains the complete original object set; adapter plumbing is verified separately.'])
    report_path=args.output_prefix.with_suffix('.json');report_path.write_text(json_text(report)+'\n')
    plot_scene(args.output_prefix.with_suffix('.png'),rows,objects,kept,xy,pose,envelope,limiter,audit['curvature'],
        before['target_speed_mps'],after['target_speed_mps'])
    print('RECORDED_NOT_FIXED: nominal',before['target_speed_mps'],'->',after['target_speed_mps'])
    print('Hard guardian unchanged; outputs:',report_path,fixture,args.output_prefix.with_suffix('.png'))


if __name__=='__main__':main()
