"""Collect approach and reversal windows from physically executed, training-only parking demonstrations."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from parking_rl.env import load_config
from parking_rl.model import footprint
from parking_rl.multimap_env import MultiMapParkingEnv


def collect(project, archive):
    episodes = json.loads((archive/'new_episodes.json').read_text())
    with np.load(archive/'new_samples.npz') as data:
        actions = data['actions']
        original = data['observations']
    env = MultiMapParkingEnv(load_config(project/'config.yaml'))
    rng = np.random.default_rng(21112026)
    starts, windows, obs, labels, weights = [], [], [], [], []
    offset = 0
    try:
        for ep in episodes:
            count = ep['decisions']
            recorded = actions[offset:offset+count]
            offset += count
            if ep['kind'] != 'entry':
                continue
            options = ep['options']
            assert env.entries[options['map_key']]['split'] == 'train'
            o,_ = env.reset(seed=ep['seed'],options=options)
            states, clearances = [], []
            for i,a in enumerate(recorded):
                np.testing.assert_allclose(o, original[offset-count+i],rtol=0,atol=1e-6)
                states.append(env.state.to_dict())
                clearances.append(env.drivable.clearance(footprint(env.state,env.c)))
                o,_,done,trunc,info = env.step(a)
                if done or trunc:
                    break
            assert i+1 == count and info['reason']=='success' and info['line_crossings']==0
            speed=np.array([s['speed'] for s in states])
            for k in np.flatnonzero((speed[1:] < -.025) & (speed[:-1] >= -.025))+1:
                prior = np.flatnonzero(speed[max(0,k-24):k] > .04)+max(0,k-24)
                if not len(prior) or np.any(speed[prior[-1]:k]<-.025):
                    continue
                start = max(0, int(prior[-1])-4)
                end = min(count,int(k)+8)
                if min(clearances[start:end]) > .8 or np.ptp([s['steer'] for s in states[start:end]]) < .12:
                    continue
                # Reset while moving toward the turn, then execute the remaining commands with fresh guards.
                opt=copy.deepcopy(options)
                opt.update(start_kind='parallel_boundary_recovery',state=copy.deepcopy(states[start]))
                seed=int(rng.integers(2**31))
                try:
                    o,_=env.reset(seed=seed,options=opt)
                except ValueError as error:
                    if 'invalid/colliding/outside' in str(error):continue
                    raise
                if env.parking_geometry():continue
                x,y,motion,clearance,actual_steer=[],[],[],[],[]
                for a in recorded[start:]:
                    x.append(o.copy());y.append(a.copy())
                    motion.append(env.state.speed);actual_steer.append(env.state.steer)
                    clearance.append(env.drivable.clearance(footprint(env.state,env.c)))
                    o,_,done,trunc,info=env.step(a)
                    if done or trunc:break
                cut=min(end-start,len(x))
                moving=np.flatnonzero(np.array(motion[:cut])>.04)
                reversing=np.flatnonzero(np.array(motion[:cut])<-.025)
                if (info['reason']!='success' or info['line_crossings'] or not len(moving) or not len(reversing)
                        or moving[0]>=reversing[-1] or min(clearance[:cut])>.8 or np.ptp(actual_steer[:cut])<.12):
                    continue
                obs.append(np.asarray(x[:cut]));labels.append(np.asarray(y[:cut]))
                starts.append(opt)
                windows.append(dict(map=ep['map_key'],target=ep['target'],source_seed=ep['seed'],source_step=start,
                                    seed=seed,samples=cut,clearance_m=min(clearance[:cut]),reason=info['reason'],
                                    line_crossings=info['line_crossings'],steer_range_deg=float(np.degrees(np.ptp(actual_steer[:cut])))))
    finally:env.close()
    if not windows:raise ValueError('No physically verified recovery windows')
    for w in windows:
        n=sum(v['map']==w['map'] for v in windows)
        weights.append(np.full(w['samples'],1/(n*w['samples'])))
    np.savez_compressed(project/'recovery.npz', observations=np.concatenate(obs),actions=np.concatenate(labels),
                        sampling_weights=np.concatenate(weights))
    (project/'starts.json').write_text(json.dumps(starts,indent=2))
    (project/'windows.json').write_text(json.dumps(windows,indent=2))
    print('accepted',len(windows),'samples',sum(w['samples'] for w in windows),'maps',sorted({w['map'] for w in windows}),flush=True)


def moving_starts(project):
    """Sample the actual forward-moving state immediately before each recorded reversal."""
    env=MultiMapParkingEnv(load_config(project/'source/config.yaml'))
    with np.load(project/'recovery.npz') as d:
        obs,actions=d['observations'],d['actions']
    source=json.loads((project/'starts.json').read_text())
    windows=json.loads((project/'windows.json').read_text())
    selected=[]
    offset=0
    try:
        for opt,w in zip(source,windows,strict=True):
            o,_=env.reset(seed=w['seed'],options=opt)
            forward=None
            for i in range(offset,offset+w['samples']):
                np.testing.assert_allclose(o,obs[i],rtol=0,atol=1e-6)
                if env.state.speed>.04 and env.state.gear==1:
                    forward=env.state.to_dict()
                if forward is not None and env.state.speed<-.025:
                    break
                o,_,_,_,_=env.step(actions[i])
            offset+=w['samples']
            if forward is None:
                raise ValueError('No forward approach in verified window')
            row=dict(opt,state=forward)
            _,info=env.reset(seed=w['seed']+1,options=row)
            if env._outside() or env._collision() or env.parking_geometry() or info['state']['speed']<=.04:
                raise ValueError('Invalid recovery approach reset')
            selected.append(row)
    finally:env.close()
    (project/'moving_starts.json').write_text(json.dumps(selected,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('project',type=Path);p.add_argument('archive',type=Path)
    args=p.parse_args();collect(args.project,args.archive);moving_starts(args.project)
