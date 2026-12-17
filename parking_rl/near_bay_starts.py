"""PPO handoff after search: stopped in D, aligned with each bay's adjacent aisle.

Start poses have an independently checked 2m forward access envelope. These
envelopes validate resets only; no route, teacher action or rollout enters PPO.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import numpy as np
import yaml
import shapely
from shapely.geometry import Polygon,Point,shape
from shapely.ops import unary_union
from .aisle_starts import entrance
from .direct_ppo import latest_bundle
from .env import ParkingEnv,load_config
from .geometry import rotation,wrap,box
from .learning import load_policy,save_bundle,write_json

BUCKETS={'before':(-3.,-1.),'alongside':(-1.,1.),'past':(1.,3.)}


def free_aisle(config):
    layout=config['layout']
    excluded=[Polygon(b['polygon']) for b in layout['bays']]
    excluded.extend(shape(item['geometry']) for item in layout.get('forbidden_regions',[]))
    excluded.extend(Polygon(p) for p in layout.get('aisle_exclusions',[]))
    excluded.extend(Polygon(box(o)) for o in layout.get('obstacles',[]) if o.get('stage',1)<=3)
    return unary_union([Polygon(p) for p in layout['aisle_polygons']]).difference(unary_union(excluded))


def lane_for_bay(config,bay):
    portal=entrance(bay)
    aisles=[Polygon(p) for p in config['layout']['aisle_polygons']]
    index=min(range(len(aisles)),key=lambda i:aisles[i].distance(Point(portal)))
    rectangle=np.asarray(aisles[index].minimum_rotated_rectangle.exterior.coords)[:-1]
    edges=np.roll(rectangle,-1,axis=0)-rectangle
    vector=edges[np.argmax(np.linalg.norm(edges,axis=1))]
    yaw=math.atan2(vector[1],vector[0])
    preferred=bay.get('aisle_heading')
    if preferred is None:
        # Orient the lane towards this bay from the saved entrance, rather than
        # picking arbitrary opposing headings. This is geometry, not road-rule evidence.
        arrival=np.asarray(config['handoff_starts']['map_entrance_local_xy'])
        preferred=math.atan2(*(portal-arrival)[::-1])
    if math.cos(wrap(yaw-preferred))<0:yaw=wrap(yaw+math.pi)
    axis=np.array([math.cos(yaw),math.sin(yaw)])
    side=np.array([-axis[1],axis[0]])
    outward=portal-np.array([bay['x'],bay['y']])
    if side@outward<0:side=-side
    return dict(aisle_index=index,yaw=float(yaw),portal=portal.tolist(),axis=axis.tolist(),side=side.tolist())


def swept_bodies(positions,yaws,vehicle,prefix=2.):
    # With fixed heading, a straight forward sweep is exactly the footprint
    # extended backwards by the prefix length, not a sparse point check.
    corners=np.array([[vehicle['front'],vehicle['width']/2],
        [vehicle['front'],-vehicle['width']/2],[-vehicle['rear']-prefix,-vehicle['width']/2],
        [-vehicle['rear']-prefix,vehicle['width']/2]])
    cs=np.cos(yaws)[:,None];sn=np.sin(yaws)[:,None]
    x=positions[:,0,None]+cs*corners[:,0]-sn*corners[:,1]
    y=positions[:,1,None]+sn*corners[:,0]+cs*corners[:,1]
    return np.stack([x,y],axis=-1)


def sample_bay(config,bay,index,seed,per_bucket,allowed,env):
    rng=np.random.default_rng(seed);lane=lane_for_bay(config,bay)
    axis=np.asarray(lane['axis']);side=np.asarray(lane['side']);portal=np.asarray(lane['portal'])
    vehicle=config['vehicle'];margin=config['simulation']['drivable_margin_m']
    radius=margin/math.cos(math.pi/32)
    offset=(vehicle['front']-vehicle['rear'])/2
    rows=[];stats={}
    goal=np.array([bay['x'],bay['y']])-rotation(bay['yaw'])@np.array([offset,0.])
    for name,(low,high) in BUCKETS.items():
        accepted=[]
        for batch in range(12):
            n=1024
            along=rng.uniform(low,high,n);stand=rng.uniform(1.8,4.5,n)
            yaws=lane['yaw']+rng.uniform(-math.radians(8),math.radians(8),n)
            centers=portal+along[:,None]*axis+stand[:,None]*side
            positions=centers-offset*np.column_stack([np.cos(yaws),np.sin(yaws)])
            sweeps=shapely.polygons(swept_bodies(positions,yaws,vehicle))
            valid=shapely.covers(allowed,shapely.buffer(sweeps,radius,quad_segs=8))
            distances=np.linalg.norm(positions-goal,axis=1)
            valid &= (distances>=3.) & (distances<=10.)
            for j in np.flatnonzero(valid):
                state=dict(x=float(positions[j,0]),y=float(positions[j,1]),yaw=float(wrap(yaws[j])),
                    speed=0.,steer=0.,gear=1)
                options=dict(stage=3,bay_index=index,state=state,start_kind='near_bay_'+name)
                try:env.reset(seed=seed+batch*n+int(j),options=options)
                except ValueError:continue
                accepted.append(options)
                if len(accepted)==per_bucket:break
            if len(accepted)==per_bucket:break
        if len(accepted)<per_bucket:
            raise ValueError(f'{bay["id"]}/{name}: only {len(accepted)} valid handoff starts; do not fabricate a pose')
        rows.extend(accepted);stats[name]=len(accepted)
    return rows,lane,stats


def build(source,output,per_bucket=16):
    root=Path(output)
    if root.exists():raise ValueError('Preserve experiments: output must be new')
    if per_bucket<2:raise ValueError('Need at least two starts per bucket')
    source=latest_bundle(source);previous=load_config(source/'config.yaml');c=copy.deepcopy(previous)
    if c['direct_ppo'].get('required_observation_inputs')!=61:
        raise ValueError('Near-bay handoff uses the existing 61-input parking policy')
    c['simulation'].pop('forward_entry',None);c.get('observation',{}).pop('forward_entry',None)
    c['simulation'].update(horizon=180.,initial_gear=1,command_speed_cap_mps=.5,
        parking_speed_cap_mps=.35,parking_slowdown_distance_m=6.,parking_speed_transition_m=2.)
    c['training'].update(stop_file=str(root/'STOP'),curriculum=False,eval_episodes=6*len(c['direct_ppo']['target_ids']))
    entrance_data=json.loads(Path('~/.ros/morai_parking/entrance.json').expanduser().read_text())
    local=(np.asarray(entrance_data['xy'])-c['layout']['world_origin'])@rotation(c['layout']['world_yaw'])
    c['handoff_starts']=dict(scope='Search stops in D near selected bay; PPO handles the parking maneuver',
        map_entrance_local_xy=local.tolist(),distance_to_goal_m=[3.,10.],
        forward_access_prefix_m=2.,heading_jitter_deg=8.,start_speed_mps=0.,start_gear=1,
        buckets={k:list(v) for k,v in BUCKETS.items()},lanes={})
    allowed=free_aisle(c);shapely.prepare(allowed)
    env=ParkingEnv(c);train_rows=[];valid_rows=[];held_rows=[];report_rows=[]
    try:
        for index,bay in enumerate(c['layout']['bays']):
            if bay['id'] not in c['direct_ppo']['target_ids']:continue
            train,lane,counts=sample_bay(c,bay,index,111000000+index,per_bucket,allowed,env)
            valid,_,_=sample_bay(c,bay,index,112000000+index,2,allowed,env)
            held,_,_=sample_bay(c,bay,index,113000000+index,2,allowed,env)
            c['handoff_starts']['lanes'][bay['id']]=lane
            train_rows.extend(train);valid_rows.extend(valid);held_rows.extend(held)
            item=dict(target=bay['id'],counts=counts,goal_distance_m=[float(min(np.linalg.norm(
                np.array([r['state']['x'],r['state']['y']])-env.goal[:2]) for r in train)),
                float(max(np.linalg.norm(np.array([r['state']['x'],r['state']['y']])-env.goal[:2]) for r in train))],lane=lane)
            report_rows.append(item);print(json.dumps(dict(target=bay['id'],counts=counts)),flush=True)
    finally:env.close()
    signature=lambda rows:{json.dumps(r['state'],sort_keys=True) for r in rows}
    if signature(train_rows)&(signature(valid_rows)|signature(held_rows)) or signature(valid_rows)&signature(held_rows):
        raise ValueError('Training/evaluation start overlap')
    c['direct_ppo'].update(training_starts=train_rows,source_bundle=str(source.resolve()),
        scope='Per-bay realistic near-aisle handoff, stopped in D; no entrance navigation; PPO parking to completion')
    c['training']['resume_timestep_floor']=json.loads((source/'metadata.json').read_text())['timesteps']
    stopped=Path('rear_parking/runs/parking_forward_entry_v4_speed/benchmark.json')
    if stopped.exists():c['training']['resume_timestep_floor']=max(c['training']['resume_timestep_floor'],json.loads(stopped.read_text())['final_timesteps'])
    root.mkdir(parents=True)
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    for split,rows in [('validation',valid_rows),('held_out',held_rows)]:
        write_json(root/(split+'.json'),dict(split=split,scope=c['direct_ppo']['scope'],cases=[dict(
            name=f'{split}_{i:03d}',stage=3,seed=114000000+i+(10000 if split=='held_out' else 0),options=row) for i,row in enumerate(rows)]))
    model,norm=load_policy(source,previous)
    try:save_bundle(model,c,root/'warm_start',norm)
    finally:
        if norm is not None:norm.close()
    report=dict(source=str(source.resolve()),targets=len(report_rows),training_starts=len(train_rows),
        validation_starts=len(valid_rows),held_out_starts=len(held_rows),per_bay=report_rows,
        start_state='stopped in D, outside every bay, aligned with its adjacent aisle',
        access_evidence='Exact 2m forward swept body plus 0.12m margin inside mapped free aisle',
        heading_direction_source='Configured aisle heading, else closest aisle axis towards bay from map entrance',
        direction_rules='No one-way traffic restriction inferred from geometry',
        entry_gate_required=False,ppo_goal='rear parking fully inside selected bay, aligned and stopped',
        weights_and_normalization='parking policy copied; speed envelope explicitly changed',
        live_deployment_changed=False,commands_sent=False)
    write_json(root/'provenance.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='rear_parking/runs/parking_map_catalog_v4')
    p.add_argument('--output',default='rear_parking/configs/ppo_near_bay_v5')
    p.add_argument('--per-bucket',type=int,default=16)
    a=p.parse_args();report=build(a.source,a.output,a.per_bucket)
    print(json.dumps({k:v for k,v in report.items() if k!='per_bay'},indent=2))


if __name__=='__main__':main()
