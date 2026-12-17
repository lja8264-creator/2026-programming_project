"""Physical expert snapshots for new parallel skills; full-start tests stay separate."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import yaml
from .env import load_config,ParkingEnv
from .parallel_parking import ParallelReference
from .learning import fixed_cases,write_json
from .model import footprint


BANDS={'finish':(.30,.75),'entry_late':(.75,3.),'entry_early':(3.,7.)}


def matching_band(env):
    distance,angle=env.errors()
    for name,(lo,hi) in BANDS.items():
        if lo<=distance<=hi and (name!='finish' or angle<.12):return name
    return None


def build(config,dataset,output):
    c=copy.deepcopy(config);root=Path(dataset);desc=json.loads((root/'dataset.json').read_text())
    with np.load(root/'train.npz') as d:actions=d['actions'].copy();ids=d['episode_ids'].copy()
    e=ParkingEnv(c);catalog={};episodes=0
    try:
        for ordinal,episode in enumerate(desc['splits']['train']['episodes']):
            if episode.get('parking_style')!='parallel':continue
            index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==episode['target_id'])
            e.reset(seed=episode['seed'],options=dict(stage=3,bay_index=index,state=episode['initial'],start_kind='aisle'))
            candidates={key:[] for key in BANDS};step=0
            for a in [*[x['action'] for x in episode.get('recovery_prefix',[])],*actions[ids==ordinal]]:
                band=matching_band(e)
                if band and not e.success_geometry() and not e.paint.contact_ids(footprint(e.state,e.c)):
                    candidates[band].append(dict(state=e.state.to_dict(),source_seed=episode['seed'],source_step=step))
                _,_,term,trunc,_=e.step(a);step+=1
                if term or trunc:break
            target=catalog.setdefault(episode['target_id'],{name:[] for name in BANDS})
            for name,values in candidates.items():
                if not values:raise ValueError(f'No physical {name} state in demonstration {ordinal}')
                target[name].append(values[(ordinal*7)%len(values)])
            episodes+=1
        for bay in c['layout']['bays']:
            if bay.get('parking_style')=='parallel':
                bay['curriculum_starts']=catalog[bay['id']]
                bay['centering_edges']=[0,2]
        profiles=[];base=c['auto_training']['profiles'][0]
        for name in [*BANDS,'full']:
            p=copy.deepcopy(base);p['name']='parallel_'+name
            p['simulation']['parallel_curriculum_band']=None if name=='full' else name
            p['validation']=f'rear_parking/configs/validation_parallel_curriculum_{name}.json'
            profiles.append(p)
        c['simulation']['parallel_curriculum_band']='finish';c['auto_training'].update(profiles=profiles,retention_stratify_styles=True,
            comparison_manifests=['rear_parking/configs/validation_mixed_parallel.json'],retention_cases_per_profile=6,
            promotion_style_success=.8,promotion_region_success=.75)
        Path(output).write_text(yaml.safe_dump(c,sort_keys=False))
    finally:e.close()
    # New independent validation rollouts. Their actions never become training labels.
    val_env=ParkingEnv(c);banks={band:[] for band in BANDS}
    try:
        for index,bay in enumerate(c['layout']['bays']):
            if bay.get('parking_style')!='parallel':continue
            for variant in range(4):
                for retry in range(50):
                    seed=26000000+index*1000+variant*100+retry
                    obs,_=val_env.reset(seed=seed,options=dict(stage=3,bay_index=index,start_mode='aisle',parallel_full_start=True))
                    teacher=ParallelReference(c['vehicle']);states={name:[] for name in BANDS}
                    for step in range(164):
                        band=matching_band(val_env)
                        if band and not val_env.success_geometry():states[band].append(val_env.state.to_dict())
                        action,_=teacher.predict(obs);obs,_,term,trunc,info=val_env.step(action)
                        if term or trunc:break
                    if info['reason']=='success' and info['line_crossings']==0 and all(states.values()):break
                else:raise ValueError('Could not create independent parallel validation')
                for name,values in states.items():
                    state=values[(variant*3)%len(values)]
                    banks[name].append(dict(name=f'parallel_{name}_{bay["id"]}_{variant}',stage=3,seed=seed,
                        options=dict(bay_index=index,state=state,start_kind='parallel_curriculum')))
        legacy=[case for case in fixed_cases('rear_parking/configs/validation_mixed_parallel.json')
                if c['layout']['bays'][case['options']['bay_index']].get('parking_style')!='parallel']
        for name,cases in banks.items():write_json(f'rear_parking/configs/validation_parallel_curriculum_{name}.json',
            dict(split='validation',scope='Independent expert-rollout initial states, not training frames',cases=legacy+cases))
        full=json.loads(Path('rear_parking/configs/validation_mixed_parallel.json').read_text())
        write_json('rear_parking/configs/validation_parallel_curriculum_full.json',full)
        return dict(source_train_episodes=episodes,starts={k:{name:len(v) for name,v in bands.items()} for k,bands in catalog.items()},
                    validation_cases_per_band=len(legacy)+len(banks['finish']))
    finally:val_env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True);p.add_argument('--dataset',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    if Path(a.output).exists():raise ValueError('Use a new curriculum config')
    print(build(load_config(a.config),a.dataset,a.output))


if __name__=='__main__':main()
