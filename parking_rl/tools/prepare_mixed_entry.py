"""Build checked training starts and a disjoint fixed medium-difficulty validation manifest."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from parking_rl.env import load_config
from parking_rl.fresh_multimap_training import write_config
from parking_rl.geometry import box, intersects
from parking_rl.learning import write_json
from parking_rl.model import footprint
from parking_rl.multimap_env import MultiMapParkingEnv


def sample(env, key, index, tier, rng, seed):
    for attempt in range(256):
        env.map_rng = rng
        options = env._entry_options(index, tier)
        options.update(map_key=key, curriculum_stage=2)
        reset_seed = seed + 10000*attempt
        try:
            env.reset(options=options, seed=reset_seed)
        except ValueError as error:
            if 'invalid/colliding/outside' in str(error):
                continue
            raise
        if tier == 'parallel_aligned' and env.aligned_start_touches_paint():
            continue
        if env.parking_geometry() or (tier in ('upper_middle','hard') and intersects(footprint(env.state,env.c),box(env.bay))):
            continue
        return options, reset_seed, attempt+1
    raise ValueError(f'No usable {tier} start for {key}, bay index {index}')


def prepare(config_path, output):
    output.mkdir(parents=True, exist_ok=False)
    config = load_config(config_path)
    rule = config['multimap_training']
    rule.update(start_stage=2, next_stage_probability=0., entry_mix=dict(probabilities=[.25,.55,.2]))
    env = MultiMapParkingEnv(config)
    bank, cases = [], []
    try:
        for key, entry in env.entries.items():
            if entry['split'] != 'train':
                continue
            env._install_map(key)
            rng = np.random.default_rng(501)
            for index,bay in enumerate(env.config['layout']['bays']):
                if bay['id'] not in env._read_map(key)['target_ids']:
                    continue
                for tier in ('easy','medium','hard'):
                    opt,_,tries = sample(env,key,index,tier,rng,100)
                    bank.append(dict(map=key,bay=bay['id'],tier=tier,attempts=tries,options=opt))
        keys = ['main']+[k for k,e in env.entries.items() if e['split']=='validation']
        for m,key in enumerate(keys):
            env._install_map(key)
            rng = np.random.default_rng(4927183+m)
            groups = defaultdict(list)
            for index,bay in enumerate(env.config['layout']['bays']):
                if bay['id'] in env._read_map(key)['target_ids']:
                    family = 'parallel' if bay.get('parking_style')=='parallel' else 'angled' if bay['id'].startswith('angled_') else 'ordinary'
                    groups[family].append(index)
            for g,(family,ids) in enumerate(sorted(groups.items())):
                for n in range(4):
                    opt,seed,_ = sample(env,key,ids[(m*4+n)%len(ids)],'medium',rng,49180000+1000*m+100*g+n)
                    cases.append(dict(name=f'medium_{key}_{family}_{n}',stage=3,seed=seed,map_key=key,
                                      task_group=family,curriculum_stage=2,options=opt))
    finally:
        env.close()
    starts = output/'target_coverage.json'
    validation = output/'medium_validation.json'
    write_json(starts,bank)
    write_json(validation,dict(split='validation',cases=cases))
    rule['entry_mix'].update(start_bank=str(starts), start_bank_sha256=hashlib.sha256(starts.read_bytes()).hexdigest(),
                             validation=str(validation))
    write_config(output/'config.yaml',config)


def add_upper_middle(config_path, output):
    """Extend an active three-tier curriculum while preserving its fixed medium cases."""
    config = load_config(config_path)
    mix = config['multimap_training']['entry_mix']
    if len(mix['probabilities']) != 3:
        raise ValueError('Expected the existing three-tier configuration')
    env = MultiMapParkingEnv(config)
    bank = json.loads(Path(mix['start_bank']).read_text())
    cases = []
    try:
        for m,(key,entry) in enumerate(env.entries.items()):
            if entry['split'] not in ('train','validation'):
                continue
            env._install_map(key)
            rng = np.random.default_rng(612106+m)
            groups = defaultdict(list)
            for idx,bay in enumerate(env.config['layout']['bays']):
                if bay['id'] not in env._read_map(key)['target_ids']:
                    continue
                family = 'parallel' if bay.get('parking_style')=='parallel' else 'angled' if bay['id'].startswith('angled_') else 'ordinary'
                groups[family].append(idx)
                if entry['split']=='train':
                    opt,_,tries = sample(env,key,idx,'upper_middle',rng,81236)
                    bank.append(dict(map=key,bay=bay['id'],tier='upper_middle',attempts=tries,options=opt))
            if key=='main' or entry['split']=='validation':
                validation_rng = np.random.default_rng(278945+m)
                for g,(family,ids) in enumerate(sorted(groups.items())):
                    for n in range(4):
                        opt,seed,_ = sample(env,key,ids[(m+n)%len(ids)],'upper_middle',validation_rng,83120000+1000*m+10*g+n)
                        cases.append(dict(name=f'upper_middle_{key}_{family}_{n}',stage=3,seed=seed,map_key=key,
                                          task_group=family,curriculum_stage=2,options=opt))
    finally:
        env.close()
    output.mkdir(parents=True,exist_ok=False)
    starts = output/'target_coverage.json'
    validation = output/'upper_middle_validation.json'
    write_json(starts,bank)
    write_json(validation,dict(split='validation',cases=cases))
    mix.update(probabilities=[.25,.45,.20,.10],start_bank=str(starts),start_bank_sha256=hashlib.sha256(starts.read_bytes()).hexdigest(),
               upper_middle_validation=str(validation))
    write_config(output/'config.yaml',config)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--upper-middle',action='store_true')
    args = p.parse_args()
    build = add_upper_middle if args.upper_middle else prepare
    build(args.config,args.output.resolve())
