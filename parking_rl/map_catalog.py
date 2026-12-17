"""Connect complete mapped individual bays to PPO without splitting area groups.

Map geometry/whole-body access is checked separately from vacancy and learned
policy success. No new aisle is invented and no driving path is fed to PPO.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import yaml
from shapely.geometry import Polygon,LineString,mapping
from shapely.ops import polygonize,unary_union,nearest_points
from .env import ParkingEnv,load_config
from .geometry import rotation,wrap
from .layout_import import measure_bay
from .map_corrections import connect_surveyed_entrances, remove_triangular_fragments
from .model import State,footprint
from .rviz_layout import snap_polygon
from .direct_ppo import latest_bundle
from .learning import load_policy,save_bundle,write_json

CONFIG='rear_parking/configs/ppo_map_catalog_v4/config.yaml'
RUN='rear_parking/runs/parking_map_catalog_v4'


def closed_faces(lines,tolerance=.15):
    segments=np.asarray([line['points'] for line in lines if line['kind']=='parking_paint'],float)
    extended=[]
    for a,b in segments:
        length=float(np.linalg.norm(b-a))
        if length<=1e-6:continue
        direction=(b-a)/length
        extended.append(LineString([a-tolerance*direction,b+tolerance*direction]))
    accepted=[];rejected=[]
    for face in polygonize(unary_union(extended)):
        vertices=np.asarray(face.simplify(.025,preserve_topology=True).exterior.coords)[:-1]
        try:
            if len(vertices)!=4:raise ValueError('Not four supported corners')
            vertices,support=snap_polygon(vertices,segments,tolerance=tolerance)
            measured=measure_bay(vertices,'candidate','PAINT_SUPPORTED_INDIVIDUAL',vertices.mean(0))
            accepted.append((measured,support))
        except ValueError as exc:rejected.append(dict(area_m2=float(face.area),reason=str(exc)))
    return sorted(accepted,key=lambda item:(round(item[0]['x'],3),round(item[0]['y'],3))),rejected


def world_bay(bay,layout):
    b=copy.deepcopy(bay);origin=np.asarray(layout['world_origin']);turn=rotation(layout['world_yaw'])
    xy=np.array([b['x'],b['y']])@turn.T+origin
    b.update(x=float(xy[0]),y=float(xy[1]),yaw=float(wrap(b['yaw']+layout['world_yaw'])),
        polygon=(np.asarray(b['polygon'])@turn.T+origin).tolist())
    return b


def access_options(bay,all_bays,aisle,vehicle,extra,margin=.12):
    p=Polygon(bay['polygon']);others=[Polygon(b['polygon']) for b in all_bays if b['id']!=bay['id']]
    region=unary_union([aisle,p]).difference(unary_union([*others,*extra]))
    result=[];center=np.array([bay['x'],bay['y']]);base=bay['yaw']
    for flip in [0.,math.pi]:
        yaw=float(wrap(base+flip));axis=np.array([math.cos(yaw),math.sin(yaw)])
        rear=center-axis*(vehicle['front']-vehicle['rear'])/2
        body=Polygon(footprint(State(*rear,yaw,gear=-1),vehicle))
        if not p.covers(body.buffer(margin)):continue
        for distance in np.arange(5.,6.26,.25):
            xy=rear+axis*distance;state=State(float(xy[0]),float(xy[1]),yaw,gear=-1)
            start=Polygon(footprint(state,vehicle));sweep=unary_union([body,start]).convex_hull
            if aisle.covers(start.buffer(margin)) and region.covers(sweep.buffer(margin)):
                result.append(dict(kind='end_entry',yaw=yaw,start_world=state.to_dict(),
                    evidence='Whole-body straight access envelope in existing mapped aisle; not a follower path'))
                break
        # A side-entry candidate must sit beside the bay, not beyond its end.
        # Both headings are geometrically permitted; this does not infer road rules.
        for side in [-1,1]:
            normal=np.array([-axis[1],axis[0]])*side
            for offset in [0.,-.5,.5]:
                xy=rear+normal*(bay['width']/2+vehicle['width']/2+.30)+axis*offset
                state=State(float(xy[0]),float(xy[1]),yaw,gear=-1)
                start=Polygon(footprint(state,vehicle))
                if aisle.covers(start.buffer(margin)) and region.covers(start.buffer(margin)):
                    result.append(dict(kind='side_entry',yaw=yaw,start_world=state.to_dict(),side=side,
                        evidence='Whole-body valid goal and adjacent parallel start; maneuver success unverified'))
                    break
    return result


def generate_starts(config,previous_starts,per_bay=16):
    """Balanced complete-episode starts, never reference paths or teacher actions."""
    env=ParkingEnv(config);indices={b['id']:i for i,b in enumerate(config['layout']['bays'])}
    pools={key:[] for key in config['direct_ppo']['target_ids']}
    for row in previous_starts:
        key=config['layout']['bays'][row['bay_index']]['id']
        if key not in pools:continue
        try:env.reset(options=row)
        except ValueError:continue
        pools[key].append(copy.deepcopy(row['state']))
    def sample(key,seed,count):
        rng=np.random.default_rng(seed);index=indices[key];bay=config['layout']['bays'][index]
        bases=pools[key]+[o['start'] for o in bay.get('access_options',[]) if abs(wrap(o['yaw']-bay['yaw']))<.1]
        if not bases:raise ValueError('No independently valid approach state for '+key)
        rows=[]
        for attempt in range(count*1000):
            base=copy.deepcopy(bases[int(rng.integers(len(bases)))]);angle=base['yaw']
            mode=len(rows)%4;spread=[.08,.15,.25,.35][mode]
            xy=np.array([base['x'],base['y']])+rotation(angle)@rng.uniform([-spread,-spread],[spread,spread])
            state=dict(base,x=float(xy[0]),y=float(xy[1]),yaw=float(wrap(angle+rng.uniform(-spread,spread))),gear=int(rng.choice([-1,1])))
            options=dict(stage=3,bay_index=index,state=state,start_kind='mapped_'+bay.get('parking_style','rviz_rear'))
            try:env.reset(seed=seed+attempt,options=options)
            except ValueError:continue
            # New bays always start with the full body outside the selected bay.
            if key not in pools or not pools[key]:
                if Polygon(footprint(env.state,env.c)).intersects(Polygon(bay['polygon'])):continue
            rows.append(options)
            if len(rows)==count:return rows
        raise ValueError('Insufficient valid sampled starts for '+key)
    train=[];validation=[];held=[]
    try:
        for i,key in enumerate(config['direct_ppo']['target_ids']):
            train.extend(sample(key,101000000+i,per_bay));validation.extend(sample(key,102000000+i,4));held.extend(sample(key,103000000+i,4))
    finally:env.close()
    signature=lambda rows:{json.dumps(r['state'],sort_keys=True) for r in rows}
    if signature(train)&(signature(validation)|signature(held)) or signature(validation)&signature(held):raise ValueError('Train/evaluation overlap')
    return train,validation,held


def build(source,output,map_path='src/morai_navigation/maps/katri/parking_space_set.json',trace_path='config/topdown_parking_lines.json',aisles_path=None):
    root=Path(output)
    if root.exists():raise ValueError('Preserve earlier catalogues: use a new output')
    source=latest_bundle(source);c=load_config(source/'config.yaml')
    previous_starts=copy.deepcopy(c['direct_ppo']['training_starts'])
    if c.get('direct_ppo',{}).get('required_observation_inputs')!=61:raise ValueError('Expected boundary-aware 61-input source')
    trace=json.loads(Path(trace_path).read_text());raw=json.loads(Path(map_path).read_text())
    if trace['frame_id']!=c['layout']['world_frame'] or trace['map_id']!=1:raise ValueError('Map frame mismatch')
    layout=c['layout'];original=[world_bay(b,layout) for b in layout['bays']]
    if aisles_path is not None:
        surveyed=json.loads(Path(aisles_path).read_text())
        if surveyed.get('frame_id')!=layout['world_frame'] or surveyed.get('map_id')!=1 or not surveyed.get('polygons'):
            raise ValueError('Aisle survey must contain world-frame polygons for map 1')
        for points in surveyed['polygons']:
            array=np.asarray(points,float)
            if array.ndim!=2 or array.shape[1]!=2 or len(array)<3 or not np.isfinite(array).all():raise ValueError('Invalid surveyed aisle points')
            polygon=Polygon(array)
            if not polygon.is_valid or polygon.area<1.:raise ValueError('Invalid surveyed aisle polygon')
            layout['aisle_polygons'].append(((array-layout['world_origin'])@rotation(layout['world_yaw'])).tolist())
        layout['additional_aisle_survey']=dict(path=str(Path(aisles_path).resolve()),sha256=hashlib.sha256(Path(aisles_path).read_bytes()).hexdigest())
    bays=copy.deepcopy(original);old_ids={b['id'] for b in original};faces,rejected=closed_faces(trace['lines'])
    for measured,support in faces:
        p=Polygon(measured['polygon'])
        duplicate=next((b for b in bays if p.intersection(Polygon(b['polygon'])).area/p.union(Polygon(b['polygon'])).area>.80),None)
        if duplicate:
            duplicate['paint_support_segments']=support;continue
        measured.update(id=f'bay_{len(bays)+1:02d}',display_name=f'{len(bays)+1:02d}',
            paint_support_segments=support,boundary_line_width=.09,geometry_tolerance_m=.15)
        bays.append(measured)
    raw_records=[];groups=[]
    for row in raw:
        p=Polygon(np.asarray(row['points'],float)[:,:2]);record=dict(map_id=row['idx'],polygon=list(p.exterior.coords)[:-1],
            occupancy='UNKNOWN',source='MGEO_PARKING_SPACE_SET')
        try:
            nearest=nearest_points(p,unary_union([Polygon(b['polygon']) for b in original]))[1]
            b=measure_bay(row['points'],'map_'+row['idx'],'MGEO_INDIVIDUAL_POLYGON',np.array(nearest.coords[0]))
            matches=[q['id'] for q in bays if np.linalg.norm(np.array([q['x'],q['y']])-np.array([b['x'],b['y']]))<1.
                and p.intersection(Polygon(q['polygon'])).area/min(p.area,Polygon(q['polygon']).area)>.70]
            if matches:record.update(kind='individual_alias',bay_ids=matches)
            else:
                b.update(display_name=row['idx'],boundary_line_width=.09,geometry_tolerance_m=None)
                bays.append(b);record.update(kind='individual',bay_ids=[b['id']])
        except ValueError as exc:
            record.update(kind='area_group',reason=str(exc),bay_ids=[b['id'] for b in bays if p.intersection(Polygon(b['polygon'])).area>1.])
            groups.append((row['idx'],p))
        raw_records.append(record)
    # Unresolved area groups are never fabricated into 5m individual slots.
    # A small registration tolerance around complete paint-supported cells
    # removes thin differences between the raw MGeo outline and the paint map.
    complete=unary_union([Polygon(b['polygon']) for b in bays]).buffer(.30)
    extra=[]
    for key,p in groups:
        residual=remove_triangular_fragments(p.difference(complete))
        if residual.area>.05:
            extra.append((key,residual))
    aisle=unary_union([Polygon(np.asarray(p)@rotation(layout['world_yaw']).T+layout['world_origin']) for p in layout['aisle_polygons']])
    records=[];targets=[]
    for b in bays:
        p=Polygon(b['polygon']);special=next((s['kind'] for s in trace.get('special_spaces',[]) if p.intersection(Polygon(s['polygon'])).area/p.area>.60),None)
        options=access_options(b,bays,aisle,c['vehicle'],[p for _,p in extra])
        record=dict(id=b['id'],source=b['source'],map_kind=special or 'ordinary',
            policy_success='UNVERIFIED',occupancy='UNKNOWN',access_options=options)
        goal_ok=False
        for option in options:
            if option['kind']=='end_entry':break
        else:option=options[0] if options else None
        if b['id'] in old_ids:
            record.update(state='selectable',reason='Existing surveyed target retained',entry_kind='existing')
            if options:b['access_options']=options
            targets.append(b['id'])
        elif special:record.update(state='blocked',reason='특수 표시 칸: '+special)
        elif options:
            b['yaw']=option['yaw'];b['parking_style']='parallel' if option['kind']=='side_entry' else 'rviz_rear'
            b['access_options']=options
            edges=np.roll(np.asarray(b['polygon']),-1,axis=0)-np.asarray(b['polygon'])
            center=np.array([b['x'],b['y']]);front=np.array([math.cos(b['yaw']),math.sin(b['yaw'])])
            mid=(np.asarray(b['polygon'])+np.roll(np.asarray(b['polygon']),-1,axis=0))/2
            if option['kind']=='end_entry':b['entrance_edge']=int(np.argmax((mid-center)@front))
            else:
                normal=np.array([-front[1],front[0]])*option['side'];b['entrance_edge']=int(np.argmax((mid-center)@normal))
            record.update(state='selectable',reason='Mapped individual goal and aisle access verified; PPO success not certified',entry_kind=option['kind'])
            targets.append(b['id'])
        else:
            axis=np.array([math.cos(b['yaw']),math.sin(b['yaw'])]);rear=np.array([b['x'],b['y']])-axis*(c['vehicle']['front']-c['vehicle']['rear'])/2
            goal_ok=p.covers(Polygon(footprint(State(*rear,b['yaw']),c['vehicle'])).buffer(.12))
            record.update(state='blocked',reason='연결 통로/진입 자세 미확인' if goal_ok else '차체 전체와 안전 여유가 칸에 들어가지 않음')
        b['catalog_state']=record['state'];b['catalog_reason']=record['reason'];records.append(record)
    origin=np.asarray(layout['world_origin']);turn=rotation(layout['world_yaw'])
    def local_polygon(points):return ((np.asarray(points)-origin)@turn).tolist()
    local=[]
    for b in bays:
        xy=(np.array([b['x'],b['y']])-origin)@turn
        options=copy.deepcopy(b.get('access_options',[]))
        for o in options:
            s=o.pop('start_world');xy0=(np.array([s['x'],s['y']])-origin)@turn
            o['start']=dict(s,x=float(xy0[0]),y=float(xy0[1]),yaw=float(wrap(s['yaw']-layout['world_yaw'])))
            o['yaw']=float(wrap(o['yaw']-layout['world_yaw']))
        local.append(dict(b,x=float(xy[0]),y=float(xy[1]),yaw=float(wrap(b['yaw']-layout['world_yaw'])),
            polygon=local_polygon(b['polygon']),access_options=options))
    layout['bays']=local
    connect_surveyed_entrances(layout)
    from shapely.affinity import affine_transform
    offset=-origin@turn
    matrix=[float(turn[0,0]),float(turn[1,0]),float(turn[0,1]),float(turn[1,1]),float(offset[0]),float(offset[1])]
    layout['forbidden_regions']=[dict(id='unresolved_'+key,geometry=json.loads(json.dumps(mapping(affine_transform(p,matrix))))) for key,p in extra]
    layout['map_catalog']=dict(records=records,raw_records=raw_records,unsupported_faces=rejected,
        group_registration_tolerance_m=.30,scope='Mapped geometry and configured access; no occupancy, camera or PPO success claim')
    c['direct_ppo']=dict(target_ids=targets,required_observation_inputs=61,source_bundle=str(source.resolve()),
        training_starts=[],scope='Expanded mapped targets; PPO-only, unchanged 61-input semantics',live_deployment_accepted=False)
    if aisles_path is not None:
        points=np.concatenate([np.asarray(p) for p in layout['aisle_polygons']]+[np.asarray(b['polygon']) for b in local if b['id'] in targets])
        x0,x1,y0,y1=c['simulation']['bounds']
        c['simulation']['bounds']=[min(x0,float(points[:,0].min())),max(x1,float(points[:,0].max())),
            min(y0,float(points[:,1].min())),max(y1,float(points[:,1].max()))]
    # Target and starting-state feasibility is independent of policy success.
    env=ParkingEnv(c)
    try:
        for b in local:
            if b['id'] not in targets:continue
            index=next(i for i,row in enumerate(local) if row['id']==b['id'])
            turn=rotation(b['yaw']);goal=np.array([b['x'],b['y']])-turn@np.array([(c['vehicle']['front']-c['vehicle']['rear'])/2,0.])
            try:env.reset(options=dict(stage=3,bay_index=index,state=State(*goal,b['yaw'],gear=-1).to_dict()))
            except ValueError:
                targets.remove(b['id']);b['catalog_state']='blocked';b['catalog_reason']='차체 전체 목표가 확인된 허용 영역에 들어가지 않음'
                record=next(r for r in records if r['id']==b['id']);record.update(state='blocked',reason=b['catalog_reason'])
    finally:env.close()
    train,validation,held=generate_starts(c,previous_starts)
    c['direct_ppo']['training_starts']=train
    c['training'].update(eval_episodes=len(validation),stop_file=str(root/'STOP'))
    root.mkdir(parents=True);(root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    for split,rows in [('validation',validation),('held_out',held)]:
        write_json(root/(split+'.json'),dict(split=split,scope=c['direct_ppo']['scope'],cases=[dict(
            name=f'{split}_{i:03d}',stage=3,seed=104000000+i+(10000 if split=='held_out' else 0),options=row) for i,row in enumerate(rows)]))
    model,norm=load_policy(source,c)
    try:save_bundle(model,c,root/'warm_start',norm)
    finally:
        if norm is not None:norm.close()
    write_json(root/'catalog.json',dict(records=records,raw_records=raw_records,selectable_targets=targets,
        source_map_records=len(raw),individual_bays=len(bays),selectable=len(targets),blocked=len(bays)-len(targets),
        old_targets=len(old_ids),source_sha256={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [Path(map_path),Path(trace_path)]}))
    return c


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',default='rear_parking/runs/parking_boundary_ppo_v2')
    p.add_argument('--output',default='rear_parking/configs/ppo_map_catalog_v4');p.add_argument('--aisles',help='Additional confirmed world-frame aisle survey JSON');a=p.parse_args()
    build(a.source,a.output,aisles_path=a.aisles);print('Expanded mapped individual-bay catalog; no MORAI command sent')


if __name__=='__main__':main()
