"""Reproducible procedural parking neighbourhoods, separate from surveyed maps.

The vehicle and success rules are untouched. Synthetic maps contain independent
aisles, bay dimensions/angles, neighbours and parked cars. No synthetic geometry
is represented as a real MORAI survey.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .geometry import rectangle,rotation,wrap
from .map_corrections import correct_imported_layout
from .learning import write_json


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def synthetic_layout(source,seed):
    rng=np.random.default_rng(seed);layout=copy.deepcopy(source['layout'])
    targets=source['direct_ppo']['target_ids'];old={b['id']:b for b in layout['bays']}
    unused=[b['id'] for b in layout['bays']if b['id']not in targets]
    result={};aisles=[];obstacles=[];paints=[];tile_data={}
    for i,key in enumerate(targets):
        tile=np.array([(i%5)*32.,(i//5)*32.]);parallel=old[key].get('parking_style')=='parallel'
        angled=key.startswith('angled_')
        yaw=0. if parallel else float(rng.choice([math.pi/4,math.pi/3,math.pi*.4])) if angled else math.pi/2
        width=float(rng.uniform(2.45,3.05));depth=float(rng.uniform(6.7,8.2)if parallel else rng.uniform(5.3,6.3))
        turn=rotation(yaw)
        center=tile+([0.,-width/2] if parallel else -turn[:,0]*depth/2)
        polygon=rectangle(*center,yaw,depth/2,depth/2,width)
        bay=dict(id=key,x=float(center[0]),y=float(center[1]),yaw=yaw,width=width,depth=depth,
            polygon=polygon.tolist(),entrance_edge=0 if parallel else 3,centering_edges=[0,2],
            boundary_line_width=.09,source='PROCEDURAL_PARKING_NEIGHBOURHOOD',occupancy='UNKNOWN')
        if parallel:bay['parking_style']='parallel'
        result[key]=bay
        aisle_width=float(rng.uniform(6.,9.));bottom=0. if parallel else -width*.5-.1
        aisle=np.array([[-13.,bottom],[13.,bottom],[13.,aisle_width],[-13.,aisle_width]])+tile
        aisles.append(aisle.tolist());tile_data[key]=dict(origin=tile.tolist(),aisle_width=aisle_width,
            bottom=bottom,kind='parallel'if parallel else'angled'if angled else'perpendicular')
    # Neighbour slots are forbidden by the unchanged full-body checker. Some
    # contain parked cars to vary actual obstacle rays as well as paint rays.
    for i,key in enumerate(unused):
        parent=targets[i%len(targets)];b=result[parent];turn=rotation(b['yaw'])
        side=-1 if i<len(targets)else 1
        spacing=b['depth']+.45 if b.get('parking_style')=='parallel'else b['width']+.45
        direction=turn[:,0]if b.get('parking_style')=='parallel'else turn[:,1]
        center=np.array([b['x'],b['y']])+side*spacing*direction
        q=dict(b,id=key,x=float(center[0]),y=float(center[1]))
        q['polygon']=rectangle(*center,q['yaw'],q['depth']/2,q['depth']/2,q['width']).tolist();result[key]=q
        if rng.random()<.65:
            obstacles.append(dict(x=q['x'],y=q['y'],yaw=q['yaw'],width=1.82,depth=4.47,stage=1,kind='vehicle'))
    bays=[result[b['id']]for b in layout['bays']]
    for b in bays:
        p=np.asarray(b['polygon'])
        for a,z in zip(p,np.roll(p,-1,axis=0)):
            paints.append(dict(points=[a.tolist(),z.tolist()],width=.09,kind='parking_paint'))
    layout.update(bays=bays,obstacles=obstacles,aisle_polygons=aisles,paint_lines=paints,
        aisle_exclusions=[],forbidden_regions=[],geometry_source='PROCEDURAL_PARKING_NEIGHBOURHOODS',
        world_origin=[0.,0.],world_yaw=0.,live_geometry_alignment_verified=False,
        aisle_geometry_live_verified=False,map_catalog=dict(procedural=True,seed=seed,tiles=tile_data))
    lower=np.vstack([*map(np.asarray,aisles),*[np.asarray(b['polygon'])for b in bays]]).min(0)-2
    upper=np.vstack([*map(np.asarray,aisles),*[np.asarray(b['polygon'])for b in bays]]).max(0)+2
    return layout,[float(lower[0]),float(upper[0]),float(lower[1]),float(upper[1])]


def map_config(base,spec):
    c=copy.deepcopy(base);c['layout']=copy.deepcopy(spec['layout']);c['simulation']['bounds']=list(spec['bounds'])
    c.pop('multimap_training',None)
    c.pop('training_maneuver_limits',None)
    c.pop('alignment_correction_training',None)
    c['direct_ppo'].update(training_starts=spec.get('full_starts',[]),target_ids=list(spec['target_ids']))
    for key in ['scenario_worker_buckets','scenario_worker_pools','scenario_round_offset']:
        c['direct_ppo'].pop(key,None)
    return c


def build_catalog(base,output,train_seeds=(181001,181002,181003,181004),
                  validation_seeds=(181101,181102),test_seeds=(181201,181202)):
    root=Path(output);root.mkdir(parents=True,exist_ok=False);entries=[]
    specs=[('main','train',None)]
    specs += [(f'aux_{i}','train',seed)for i,seed in enumerate(train_seeds)]
    specs += [(f'validation_map_{i}','validation',seed)for i,seed in enumerate(validation_seeds)]
    specs += [(f'test_map_{i}','held_out',seed)for i,seed in enumerate(test_seeds)]
    for key,split,seed in specs:
        layout,bounds=(copy.deepcopy(base['layout']),list(base['simulation']['bounds']))if seed is None else synthetic_layout(base,seed)
        if seed is None:
            correct_imported_layout(layout)
        spec=dict(key=key,split=split,kind='surveyed_main'if seed is None else'procedural',seed=seed,
            layout=layout,bounds=bounds,target_ids=base['direct_ppo']['target_ids'],
            full_starts=copy.deepcopy(base['direct_ppo']['training_starts'])if seed is None else[])
        path=root/f'{key}.json';write_json(path,spec)
        entries.append(dict(key=key,split=split,kind=spec['kind'],seed=seed,path=str(path.resolve()),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),layout_sha256=digest(layout)))
    hashes=[e['layout_sha256']for e in entries]
    if len(hashes)!=len(set(hashes)):raise ValueError('Duplicate map geometry across splits')
    manifest=dict(schema='parking_multimap_catalog_v1',main_probability=.75,entries=entries,
        held_out_usage='Never sampled for training or curriculum/model selection',
        generation='Independent procedural parking neighbourhoods, not real map captures')
    write_json(root/'catalog.json',manifest);return root/'catalog.json'
