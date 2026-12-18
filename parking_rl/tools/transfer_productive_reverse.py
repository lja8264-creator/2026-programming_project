"""Verify forward-setup demonstrations on each training map before including their actions."""
import argparse
import copy
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from collect_parallel_entry import goal,replay
from parking_rl.env import load_config
from parking_rl.geometry import rotation,wrap
from parking_rl.model import State,footprint
from parking_rl.multimap_env import MultiMapParkingEnv
from parking_rl.reverse_entry_progress import ReverseEntryProgress
from parking_rl.learning import write_json


def credited_window(env,result,rule):
    states=[State(**s) for s in [*result['states'],result['final']]]
    tracker=ReverseEntryProgress(rule,env.bay,env.goal,states[0].pose())
    keep=set();start=None;shift=None;setup=None;credit=0.
    for i,(a,b) in enumerate(zip(states,states[1:])):
        was_reversing=tracker.reversing
        new_forward=was_reversing or tracker.forward_angle is None
        bonus,_=tracker.update(a.pose(),b.pose(),b.gear,env.drivable.clearance(footprint(a,env.c)),
            env.drivable.clearance(footprint(b,env.c)),result['clean_steps'][i])
        if new_forward and not tracker.reversing and tracker.forward_angle is not None:start=i
        if not was_reversing and tracker.reversing:shift=i
        if bonus<=0 or start is None:continue
        keep.update(range(start,i+1));credit+=bonus
        if setup is None and shift is not None:
            angle=abs(wrap(states[shift].yaw-env.bay['yaw']))
            for j in range(shift-1,start-1,-1):
                state=states[j]
                if (state.gear==1 and state.speed>.04 and
                        abs(wrap(state.yaw-env.bay['yaw']))-angle>np.radians(2.5) and
                        np.linalg.norm(state.pose()[:2]-states[shift].pose()[:2])>.12):
                    setup=j;break
    return keep,credit,setup


def trial(args):
    config_path,project,row,key,seed=args
    c=load_config(config_path);env=MultiMapParkingEnv(c)
    try:
        opts=copy.deepcopy(row['options']);idx=opts['bay_index'];s=opts['state']
        assert env.entries[key]['split']=='train' and row['merged_split']=='train'
        src=env._read_map('main')['layout']['bays'][idx]
        env._install_map(key);dst=env.config['layout']['bays'][idx]
        local=rotation(src['yaw']).T@(np.array([s['x'],s['y']])-goal(src,env.c))
        mirror=-1 if key!='main' and local[1]<0 else 1
        local[1]*=mirror
        rng=np.random.default_rng(seed);local+=rng.uniform([-.025,-.008],[.025,.008])
        xy=goal(dst,env.c)+rotation(dst['yaw'])@local
        s.update(x=float(xy[0]),y=float(xy[1]),yaw=wrap(dst['yaw']+mirror*wrap(s['yaw']-src['yaw'])+rng.uniform(-.002,.002)))
        opts.update(map_key=key,randomize_guard=True)
        with np.load(project/'demonstrations/train.npz') as z:
            actions=z['actions'][z['episode_ids']==row['merged_episode_id']].copy()
        if mirror<0:
            steer=np.asarray(env.sim['action_encoding']['steering'])
            actions[:,0]=np.abs(steer[None,:]+steer[actions[:,0],None]).argmin(axis=1)
        result=replay(env,opts,actions,seed,set())
        if not result:return None
        keep,credit,setup=credited_window(env,result,c['multimap_training']['reverse_entry_progress'])
        if not keep:return None
        ids=sorted(keep)
        verified_start=None
        if setup is not None:
            reset=dict(opts,state=result['states'][setup],start_kind='parallel_boundary_recovery')
            suffix=replay(env,reset,result['actions'][setup:],seed+3000,set())
            if suffix and credited_window(env,suffix,c['multimap_training']['reverse_entry_progress'])[1]>0:
                verified_start=reset
        return (dict(verified_start=verified_start,map=key,target=env.bay['id'],source_episode=row['merged_episode_id'],seed=seed,options=opts,
                     samples=len(ids),credit=credit,reason='success',line_crossings=0),
                np.asarray(result['obs'])[ids],result['actions'][ids])
    finally:env.close()


def main(out,project):
    metadata=json.loads((project/'demonstrations/dataset.json').read_text())
    if hashlib.sha256((project/'demonstrations/train.npz').read_bytes()).hexdigest()!=metadata['train_sha256']:raise ValueError('Training demonstrations changed')
    source=[r for r in metadata['episodes'] if r.get('merged_split')=='train' and r.get('accepted') and
            r.get('collection_origin')=='executed_aisle_positioning_parallel_expert']
    c=load_config(out/'previous_config.yaml')
    keys=[e['key']for e in json.loads(Path(c['multimap_training']['catalog']).read_text())['entries']if e['split']=='train']
    jobs=[(out/'config.yaml',project,row,key,21112100+10*j+i)for j,row in enumerate(source) for i,key in enumerate(keys)]
    with ProcessPoolExecutor(4,mp_context=get_context('spawn'))as pool:
        accepted=[r for r in pool.map(trial,jobs) if r is not None]
    if not accepted:raise ValueError('No verified transferred examples')
    counts=Counter(r['map'] for r,_,_ in accepted)
    w=np.concatenate([np.full(len(x),1/(len(counts)*counts[r['map']]*len(x)))for r,x,_ in accepted])
    oldrule=c['training']['stability_guard']['extra_imitation']
    data=Path(oldrule['dataset'])
    assert hashlib.sha256(data.read_bytes()).hexdigest()==oldrule['sha256']
    # Keep single-map additions small until multi-map coverage is demonstrated.
    fraction=.30 if len(counts)>=3 else .10
    dst=out/'transfer_imitation.npz'
    with np.load(data)as old:
        np.savez_compressed(dst,observations=np.concatenate([old['observations'],*[x for _,x,_ in accepted]]),
            actions=np.concatenate([old['actions'],*[a for _,_,a in accepted]]),
            sampling_weights=np.r_[(1-fraction)*old['sampling_weights']/old['sampling_weights'].sum(),fraction*w])
    write_json(out/'transfer_audit.json',dict(episodes=[r for r,_,_ in accepted],attempts=len(jobs),map_counts=dict(counts),
               samples=len(w),source=str(data),sampling_fraction=fraction,sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('project',type=Path)
    args=p.parse_args();main(args.out.resolve(),args.project.resolve())
