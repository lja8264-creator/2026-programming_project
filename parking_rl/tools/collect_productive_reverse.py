"""Reweight executed training demonstrations that correct forward and reverse toward the entrance."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import numpy as np

from parking_rl.env import load_config
from parking_rl.learning import write_json
from parking_rl.model import footprint
from parking_rl.multimap_env import MultiMapParkingEnv
from parking_rl.reverse_entry_progress import ReverseEntryProgress


def replay(args):
    config_path,archive,ep,offset = args
    c=load_config(config_path)
    rule=c['multimap_training']['reverse_entry_progress']
    env=MultiMapParkingEnv(c)
    try:
        if env.entries[ep['map_key']]['split']!='train':
            raise ValueError('Expected a training map')
        obs,_=env.reset(seed=ep['seed'],options=ep['options'])
        tracker=ReverseEntryProgress(rule,env.bay,env.goal,env.state.pose())
        with np.load(archive/'new_samples.npz') as d:
            sl=slice(offset,offset+ep['decisions'])
            observations,actions=d['observations'][sl],d['actions'][sl]
        credits=[];forward_start=None;indices=set()
        for i,action in enumerate(actions):
            np.testing.assert_allclose(obs,observations[i],atol=1e-6,rtol=0)
            before=env.state.pose()
            clear=env.drivable.clearance(footprint(env.state,env.c))
            crosses=env.line_crossings
            obs,_,term,trunc,info=env.step(action)
            was_reversing=tracker.reversing
            was_forward=tracker.forward_angle is not None
            bonus,_=tracker.update(before,env.state.pose(),env.state.gear,clear,
                env.drivable.clearance(footprint(env.state,env.c)),
                info['reason'] in ('running','success') and info['line_crossings']==crosses and not env.line_active and env.estimate.valid)
            if tracker.forward_angle is not None and not tracker.reversing and (was_reversing or not was_forward):
                forward_start=i
            if bonus>0 and forward_start is not None:
                indices.update(range(forward_start,i+1));credits.append(bonus)
            if term or trunc:break
        if i+1!=len(actions) or info['reason']!='success' or info['line_crossings']:
            raise ValueError('Archived successful maneuver failed verification')
        return dict(map=ep['map_key'],target=ep['target'],seed=ep['seed'],source_episode=ep['source_episode'],
                    credit_steps=len(credits),credit_total=sum(credits),indices=sorted(offset+k for k in indices))
    finally:env.close()


def collect(project,archive):
    c=load_config(project/'config.yaml')
    prev=c['training']['stability_guard']['extra_imitation']
    original=Path(prev['dataset'])
    if hashlib.sha256(original.read_bytes()).hexdigest()!=prev['sha256']:raise ValueError('Source imitation archive changed')
    work=[];offset=0
    for ep in json.loads((archive/'new_episodes.json').read_text()):
        if ep['kind']=='entry':work.append((project/'config.yaml',archive,ep,offset))
        offset+=ep['decisions']
    with ProcessPoolExecutor(max_workers=3,mp_context=get_context('spawn')) as pool:
        reports=list(pool.map(replay,work))
    windows=[r for r in reports if r['indices']]
    if not windows:raise ValueError('No verified forward correction and reverse progress examples')
    counts=Counter(r['map']for r in windows)
    indices=np.concatenate([r['indices'] for r in windows])
    weights=np.concatenate([np.full(len(r['indices']),1/(len(counts)*counts[r['map']]*len(r['indices']))) for r in windows])
    with np.load(original) as old,np.load(archive/'new_samples.npz') as fresh:
        out=project/'imitation.npz'
        np.savez_compressed(out,observations=np.concatenate([old['observations'],fresh['observations'][indices]]),
            actions=np.concatenate([old['actions'],fresh['actions'][indices]]),
            sampling_weights=np.r_[.70*old['sampling_weights']/old['sampling_weights'].sum(),.30*weights])
    write_json(project/'imitation_audit.json',dict(episodes=reports,source=str(original),selected_windows=len(windows),
               new_sample_count=len(indices),map_counts=dict(counts),new_sampling_fraction=.30,
               sha256=hashlib.sha256(out.read_bytes()).hexdigest()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path);parser.add_argument('archive',type=Path)
    a=parser.parse_args();collect(a.project.resolve(),a.archive.resolve())
