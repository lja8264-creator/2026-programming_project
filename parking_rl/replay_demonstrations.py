"""Re-encode real episodes with observable control history by physical replay."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .learning import fingerprint,write_json
from .providers import goal_frame_features


def derive_goal_frame(source,output):
    """Deterministic feature extraction from real 48-input records; no new rewards."""
    source=Path(source);root=Path(output)
    if root.exists():raise ValueError('Preserve datasets: use a new output directory')
    old=json.loads((source/'dataset.json').read_text());c=load_config(source/'config.yaml')
    if old['source']!='truth' or not c['observation'].get('control_history') or c['observation'].get('goal_frame_features'):
        raise ValueError('Expected real truth-mode 48-input records')
    if hashlib.sha256((source/'config.yaml').read_bytes()).hexdigest()!=old['config_sha256']:raise ValueError('Source config changed')
    c['observation']['goal_frame_features']=True;root.mkdir(parents=True)
    asset=Path(c['bootstrap']['parallel_plan']);(root/'reference_plan.json').write_bytes(asset.read_bytes())
    c['bootstrap']['parallel_plan']=str((root/'reference_plan.json').resolve())
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False));env=ParkingEnv(c);report=copy.deepcopy(old)
    report.update(preprocessing=fingerprint(c),config_sha256=hashlib.sha256((root/'config.yaml').read_bytes()).hexdigest(),
        reference_plan_sha256=hashlib.sha256((root/'reference_plan.json').read_bytes()).hexdigest(),
        derived_from=dict(path=str(source.resolve()),manifest_sha256=hashlib.sha256((source/'dataset.json').read_bytes()).hexdigest()),
        derived_features='Exact transform of recorded observable scalars plus remembered first observed side; actions/rewards unchanged')
    try:
        for split in ('train','dev'):
            file=source/f'{split}.npz'
            if hashlib.sha256(file.read_bytes()).hexdigest()!=old['splits'][split]['sha256']:raise ValueError('Source arrays changed')
            with np.load(file) as data:arrays={k:data[k].copy() for k in data.files}
            raw=arrays['observations']
            if raw.shape[1]!=48:raise ValueError('Expected 48 source inputs')
            derived=np.empty((len(raw),4),np.float32)
            for ordinal,episode in enumerate(old['splits'][split]['episodes']):
                index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==episode['target_id'])
                initial,_=env.reset(seed=episode['seed'],options=dict(stage=3,bay_index=index,state=episode['initial'],start_kind=episode['start_kind']))
                for sample in np.flatnonzero(arrays['episode_ids']==ordinal):
                    derived[sample,:3]=goal_frame_features(raw[sample]);derived[sample,3]=initial[48]
            arrays['observations']=np.concatenate([raw[:,:45],derived,raw[:,45:]],axis=1)
            dest=root/f'{split}.npz';np.savez_compressed(dest,**arrays);report['splits'][split]['sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
        write_json(root/'dataset.json',report)
        return dict(inputs=52,episodes={k:len(v['episodes']) for k,v in report['splits'].items()},new_episodes_generated=False)
    finally:env.close()


def replay_history(source,output):
    source=Path(source);root=Path(output)
    if root.exists():raise ValueError('Preserve datasets: use a new output directory')
    old=json.loads((source/'dataset.json').read_text());c=load_config(source/'config.yaml')
    if c.get('observation',{}).get('control_history',False):raise ValueError('Source already contains control history')
    if hashlib.sha256((source/'config.yaml').read_bytes()).hexdigest()!=old['config_sha256']:raise ValueError('Source config changed')
    c.setdefault('observation',{})['control_history']=True
    c['bootstrap']['allow_observation_change']=True
    root.mkdir(parents=True)
    if (source/'reference_plan.json').exists():
        (root/'reference_plan.json').write_bytes((source/'reference_plan.json').read_bytes())
        c['bootstrap']['parallel_plan']=str((root/'reference_plan.json').resolve())
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False));begin=time.perf_counter();env=ParkingEnv(c)
    report=copy.deepcopy(old);report.update(preprocessing=fingerprint(c),
        config_sha256=hashlib.sha256((root/'config.yaml').read_bytes()).hexdigest(),
        replayed_from=dict(path=str(source.resolve()),manifest_sha256=hashlib.sha256((source/'dataset.json').read_bytes()).hexdigest()),
        history_source='Actual issued commands and observed speed/time during complete physical replay; no teacher phase')
    try:
        for split in ('train','dev'):
            file=source/f'{split}.npz'
            if hashlib.sha256(file.read_bytes()).hexdigest()!=old['splits'][split]['sha256']:raise ValueError('Source arrays changed')
            with np.load(file) as data:arrays={k:data[k].copy() for k in data.files}
            updated=np.empty((len(arrays['observations']),env.observation_space.shape[0]),np.float32)
            for ordinal,episode in enumerate(old['splits'][split]['episodes']):
                index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==episode['target_id'])
                obs,_=env.reset(seed=episode['seed'],options=dict(stage=3,bay_index=index,state=episode['initial'],start_kind=episode['start_kind']))
                for transition in episode.get('recovery_prefix',[]):
                    obs,reward,term,trunc,info=env.step(transition['action'])
                    if abs(reward-transition['reward'])>1e-6 or term or trunc:raise ValueError('Prefix replay changed')
                for sample in np.flatnonzero(arrays['episode_ids']==ordinal):
                    if not np.allclose(obs[:45],arrays['observations'][sample],atol=1e-6):raise ValueError('Original observation changed')
                    updated[sample]=obs
                    obs,reward,term,trunc,info=env.step(arrays['actions'][sample])
                    if abs(reward-float(arrays['rewards'][sample]))>1e-5:raise ValueError('Actual reward changed')
                if not term or trunc or info['reason']!='success' or info['line_crossings']!=0:raise ValueError('Physical full replay failed')
            arrays['observations']=updated;dest=root/f'{split}.npz';np.savez_compressed(dest,**arrays)
            report['splits'][split]['sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
            print(f'replayed {split}: {len(old["splits"][split]["episodes"])} real episodes',flush=True)
        report['history_replay_seconds']=time.perf_counter()-begin;write_json(root/'dataset.json',report)
        return dict(episodes={k:len(v['episodes']) for k,v in report['splits'].items()},seconds=report['history_replay_seconds'],inputs=env.observation_space.shape[0])
    finally:env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--goal-frame',action='store_true')
    a=parser.parse_args();print((derive_goal_frame if a.goal_frame else replay_history)(a.source,a.output))


if __name__=='__main__':main()
