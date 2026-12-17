"""Import individual parking geometry without treating MGeo areas as single bays."""
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import yaml
from .geometry import rotation,wrap


def measure_bay(points, identifier, source, approach_xy, entrance_edge=None, nominal=None):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1] not in (2,3):raise ValueError('Invalid polygon')
    p=p[:,:2]
    if len(p)==5 and np.linalg.norm(p[0]-p[-1])<1e-4:p=p[:-1]
    if p.shape!=(4,2) or not np.isfinite(p).all():raise ValueError('Need four individual bay corners')
    edges=np.roll(p,-1,axis=0)-p;length=np.linalg.norm(edges,axis=1)
    if np.min(length)<.1:raise ValueError('Degenerate bay')
    turns=np.array([np.linalg.det(np.stack([a,b])) for a,b in zip(edges,np.roll(edges,-1,axis=0))])
    if not (np.all(turns>0) or np.all(turns<0)):raise ValueError('Need convex ordered polygon')
    units=edges/length[:,None]
    if abs(units[0]@units[2])<.99 or abs(units[1]@units[3])<.99 or abs(units[0]@units[1])>.15:
        raise ValueError('Nonrectangular area is not a verified individual bay')
    pair=np.array([(length[0]+length[2])/2,(length[1]+length[3])/2])
    long_index=int(np.argmax(pair));axis=units[long_index]-units[long_index+2];axis/=np.linalg.norm(axis)
    center=p.mean(0)
    toward=np.asarray(approach_xy)-center
    if entrance_edge is not None:
        if entrance_edge not in range(4):raise ValueError('Invalid entrance edge')
        if length[entrance_edge]>pair.min()+.2:raise ValueError('Entrance must be a short edge')
        toward=(p[entrance_edge]+p[(entrance_edge+1)%4])/2-center
    if axis@toward<0:axis=-axis
    yaw=math.atan2(axis[1],axis[0]);local=(p-center)@rotation(yaw)
    depth=float(np.ptp(local[:,0]));width=float(np.ptp(local[:,1]))
    if not (4.5<depth<6.5 and 1.95<width<3.5):raise ValueError('Not a supported individual passenger-car bay')
    if nominal and (abs(depth-nominal[1])>.15 or abs(width-nominal[0])>.15):
        raise ValueError('Map area outline disagrees with individual-bay dimensions')
    return dict(id=str(identifier),x=float(center[0]),y=float(center[1]),yaw=yaw,
                width=width,depth=depth,polygon=p.tolist(),source=source,
                occupancy='UNKNOWN',nominal_dimensions=nominal)


def import_nearby(config, map_path, trace_path, pose_report_path, radius=10., count=3):
    report=json.loads(Path(pose_report_path).read_text());state=report.get('latest',{}).get('/vehicle/state')
    if not state or state.get('status')!=1 or state.get('frame')!='mgeo_local' or not 0<=state.get('age_s',1)<=.3:
        raise ValueError('Need a valid, fresh mgeo_local vehicle observation report')
    telemetry=report.get('latest',{}).get('/vehicle/parking_telemetry',{})
    if telemetry.get('map_id')!=1:raise ValueError('KATRI import requires confirmed map_id=1')
    pose=np.asarray(state['pose'][:2],float);candidates=[];rejected={}
    for row in json.loads(Path(map_path).read_text()):
        try:
            bay=measure_bay(row['points'],row['idx'],'MGEO_INDIVIDUAL_POLYGON',pose,
                            nominal=[row['width'],row['length']])
            if np.linalg.norm(np.array([bay['x'],bay['y']])-pose)<=radius:candidates.append(bay)
        except ValueError as error:rejected[row['idx']]=str(error)
    source='MGEO_INDIVIDUAL_POLYGON'
    if not candidates:
        traced=json.loads(Path(trace_path).read_text())
        if traced.get('map_id')!=1 or traced.get('frame_id')!='mgeo_local':raise ValueError('Trace frame/map mismatch')
        for row in traced['selectable_bays']:
            if row.get('kind')!='standard_angled':continue
            try:
                bay=measure_bay(row['polygon'],row['id'],'MAP_REGISTERED_USER_TRACE',pose,row['entrance_edge'])
                if np.linalg.norm(np.array([bay['x'],bay['y']])-pose)<=radius:candidates.append(bay)
            except ValueError as error:rejected[row['id']]=str(error)
        source='MAP_REGISTERED_USER_TRACE'
    if not candidates:raise ValueError('No verified individual bay near the supplied vehicle position')
    target=min(candidates,key=lambda b:np.linalg.norm(np.array([b['x'],b['y']])-pose))
    center=np.array([target['x'],target['y']]);yaw=target['yaw'];r=rotation(yaw)
    neighbors=[b for b in candidates if b['id']!=target['id'] and abs(wrap(b['yaw']-yaw))<math.radians(15)]
    neighbors.sort(key=lambda b:np.linalg.norm(np.array([b['x'],b['y']])-center))
    selected=[target,*neighbors[:max(0,count-1)]];bays=[]
    for bay in selected:
        local=(np.array([bay['x'],bay['y']])-center)@r
        bays.append(dict(bay,x=float(local[0]),y=float(local[1]),yaw=wrap(bay['yaw']-yaw),
                         polygon=((np.asarray(bay['polygon'])-center)@r).tolist()))
    result=copy.deepcopy(config)
    result['provenance']='map_based_bays_unvalidated_dynamics'
    result['layout']=dict(bays=bays,obstacles=[],geometry_source=source,
                          occupancy_source='UNKNOWN_NOT_INFERRED_FROM_MAP',
                          stage4_neighbor_vehicles='SYNTHETIC_NOT_LIVE_OCCUPANCY',
                          world_frame='mgeo_local',world_origin=center.tolist(),world_yaw=yaw,
                          target_id=target['id'])
    # Keep the selected target centered without changing its physical dimensions.
    vertices=np.concatenate([np.asarray(b['polygon']) for b in bays])
    result['simulation']['bounds']=[float(min(-12.,vertices[:,0].min()-3)),float(max(12.,vertices[:,0].max()+8)),
                                    float(min(-10.,vertices[:,1].min()-4)),float(max(10.,vertices[:,1].max()+4))]
    audit=dict(source=source,target_id=target['id'],vehicle_observation=state,selection_radius_m=radius,
               world_origin=center.tolist(),world_yaw=yaw,
               target_distance_from_observed_vehicle_m=float(np.linalg.norm(center-pose)),
               bays=bays,rejected_areas=rejected,occupancy='UNKNOWN',live_geometry_alignment_verified=False,
               inputs={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (map_path,trace_path,pose_report_path)})
    return result,audit


def scenario_manifest(config, split):
    """Independent validation/test starts expressed in each imported bay frame."""
    if split not in ('validation','held_out'):raise ValueError('Unknown split')
    offset=0 if split=='validation' else 1;cases=[]
    vehicle=config['vehicle'];bays=config['layout']['bays']
    for stage in range(1,6):
        for i in range(4):
            index=0 if stage<3 else (i+offset)%len(bays);bay=bays[index];yaw=bay['yaw']
            center=np.array([bay['x'],bay['y']]);r=rotation(yaw)
            goal=center-r@np.array([(vehicle['front']-vehicle['rear'])/2,0.])
            if stage==1:
                xy=goal+r@np.array([1.45+i*.3+offset*.07,(-1)**i*.05]);angle=yaw+(-1)**i*.012
            elif stage==5:
                xy=np.array([4.6,bay['y']+(-1)**i*.6]);angle=yaw+(-1)**i*1.5
            else:
                xy=goal+r@np.array([2.5+i*.45+offset*.08,(-1)**i*(.18+offset*.02)])
                angle=yaw+(-1)**i*(.08+i*.01)
            cases.append(dict(name=f'{split}_s{stage}_{i}',stage=stage,seed=80000+offset*1000+stage*100+i,
                              options=dict(bay_index=index,state=dict(x=float(xy[0]),y=float(xy[1]),yaw=wrap(angle)))))
    return dict(split=split,purpose='independent explicit starts for imported bay geometry',
                layout_target_id=config['layout']['target_id'],cases=cases)


def main():
    import argparse
    from .env import load_config
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',default='rear_parking/configs/example.yaml')
    p.add_argument('--map',default='src/morai_navigation/maps/katri/parking_space_set.json')
    p.add_argument('--trace',default='config/topdown_parking_lines.json')
    p.add_argument('--pose-report',required=True);p.add_argument('--output',required=True)
    p.add_argument('--report',default='rear_parking/reports/parking_layout_import.json')
    p.add_argument('--validation-output');p.add_argument('--held-out-output')
    args=p.parse_args();config,audit=import_nearby(load_config(args.base),args.map,args.trace,args.pose_report)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text('# Map-based individual bays; dynamics and occupancy are NOT live calibrated.\n'+yaml.safe_dump(config,sort_keys=False))
    Path(args.report).parent.mkdir(parents=True,exist_ok=True);Path(args.report).write_text(json.dumps(audit,indent=2)+'\n')
    for output,split in ((args.validation_output,'validation'),(args.held_out_output,'held_out')):
        if output:
            Path(output).parent.mkdir(parents=True,exist_ok=True)
            Path(output).write_text(json.dumps(scenario_manifest(config,split),indent=2)+'\n')
    print(json.dumps(dict(output=args.output,target_id=audit['target_id'],source=audit['source'],
                         bays=[dict(id=b['id'],width=b['width'],depth=b['depth']) for b in audit['bays']]),indent=2))


if __name__=='__main__':main()
