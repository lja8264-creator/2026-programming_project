"""Restore concurrent ordinary/full/entry/finish PPO exposure in eight workers."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import yaml
from .env import load_config
from .learning import fingerprint,write_json
from .auto_train import apply_profile


def select_cases(cases,config,targets,count,seed):
    rng=np.random.default_rng(seed);groups={target:[] for target in targets}
    for row in cases:
        target=config['layout']['bays'][row['options']['bay_index']]['id']
        if target in groups:groups[target].append(copy.deepcopy(row))
    if any(not rows for rows in groups.values()):raise ValueError('Missing ordinary evaluation targets')
    for rows in groups.values():rng.shuffle(rows)
    selected=[];cursor=0
    while len(selected)<count:
        for rows in groups.values():
            if cursor<len(rows):selected.append(rows[cursor])
            if len(selected)==count:return selected
        cursor+=1
        if cursor>max(map(len,groups.values())):raise ValueError('Insufficient independent ordinary cases')


def build(parent,source,output):
    parent=Path(parent).resolve();source=Path(source).resolve();root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve existing projects: choose a new output')
    c=load_config(parent/'config.yaml');original=load_config(source/'config.yaml')
    meta=json.loads((source/'metadata.json').read_text())
    if fingerprint(c)!=fingerprint(original):raise ValueError('Policy contract differs')
    if hashlib.sha256((source/'model.zip').read_bytes()).hexdigest()!=meta['model_sha256']:raise ValueError('Source checkpoint changed')
    root.mkdir(parents=True);shutil.copytree(source,root/'warm_start')
    parallel=[b['id'] for b in c['layout']['bays'] if b.get('parking_style')=='parallel']
    ordinary=[copy.deepcopy(r) for r in original['direct_ppo']['training_starts']
        if c['layout']['bays'][r['bay_index']]['id'] not in parallel]
    ordinary_ids=sorted({c['layout']['bays'][r['bay_index']]['id'] for r in ordinary})
    banks={'ordinary':ordinary};cases={};held={}
    for group,stage in [('parallel_full','full'),('parallel_entry','entry'),('parallel_finish','finish')]:
        banks[group]=json.loads((parent/stage/'starts.json').read_text())['starts']
        cases[group]=json.loads((parent/stage/'validation.json').read_text())['cases']
        held[group]=json.loads((parent/stage/'held_out.json').read_text())['cases']
    base=Path(__file__).resolve().parents[3]
    ordinary_valid=json.loads((base/'rear_parking/runs/mixed_parking_rehearsal_20261113/ordinary_validation.json').read_text())['cases']
    ordinary_held=json.loads((base/'rear_parking/configs/ppo_parking_curriculum_v6/all_twenty_one/held_out.json').read_text())['cases']
    cases['ordinary']=select_cases(ordinary_valid,c,ordinary_ids,100,202611153)
    held['ordinary']=select_cases(ordinary_held,c,ordinary_ids,100,202611154)
    order=['ordinary','parallel_full','parallel_entry','parallel_finish'];train=[];validation=[];heldout=[];buckets=[]
    for group in order:
        train+=copy.deepcopy(banks[group])
        bucket=dict(name=group,workers=2,target_ids=ordinary_ids if group=='ordinary' else parallel)
        if group!='ordinary':bucket['start_kinds']=sorted({r['start_kind'] for r in banks[group]})
        buckets.append(bucket)
        for split,source_cases,destination in [('validation',cases[group],validation),('held_out',held[group],heldout)]:
            local=[]
            for i,case in enumerate(source_cases):
                row=copy.deepcopy(case);row.update(name=f'{group}_{split}_{i:03d}',task_group=group)
                local.append(row)
            write_json(root/(group+'_'+split+'.json'),dict(split=split,cases=local))
            destination+=local
    write_json(root/'starts.json',dict(starts=train));write_json(root/'validation.json',dict(split='validation',cases=validation))
    write_json(root/'held_out.json',dict(split='held_out',cases=heldout))
    shutil.copy2(parent/'ordinary_retention.json',root/'ordinary_retention.json')
    c.pop('training_rehearsal',None)
    c['direct_ppo'].pop('scenario_worker_pools',None);c['direct_ppo'].pop('focus_worker_fraction',None)
    c['direct_ppo']['scenario_worker_buckets']=buckets
    rule=dict(schema='parking_generalization_v1',focus_targets=parallel,position_jitter_m=.2,yaw_jitter_deg=3.,
        rehearsal_position_jitter_m=.2,rehearsal_yaw_jitter_deg=3.,park_start_probability=.25,
        live_speed_deadband_mps=.01,require_unfinished=True,by_start_kind={
            'parallel_finish':dict(position_jitter_m=.04,yaw_jitter_deg=1.,park_start_probability=.1,require_outside_bay=False),
            'parallel_entry':dict(position_jitter_m=.15,yaw_jitter_deg=3.,park_start_probability=.1,require_outside_bay=False),
            'parallel_full_outside':dict(position_jitter_m=.35,yaw_jitter_deg=8.,park_start_probability=.25,require_outside_bay=True)})
    targets=ordinary_ids+parallel
    profile=dict(name='all_scenarios',target_ids=targets,start_bank=str(root/'starts.json'),
        validation=str(root/'validation.json'),held_out=str(root/'held_out.json'),
        generalization_training=rule,simulation=dict(horizon=180.))
    c['auto_training'].update(profiles=[profile],start_profile=0,resume_best={},resume_promotion_streak=0,
        resume_stale_rounds=0,resume_zero_success_rounds=0,resume_steering_limit_rounds=0,
        comparison_manifests=[],retention_manifests=[str(root/'ordinary_retention.json')],
        promotion_task_group_success=.8,validate_baseline=True)
    c['training'].update(num_envs=8,evaluation_workers=2,total_rollout_steps=2048,n_steps=256,
        stop_file=str(root/'STOP'))
    c['speed_profile_training']=dict(warm_start=str(root/'warm_start'))
    apply_profile(c,profile)
    if fingerprint(c)!=fingerprint(original):raise ValueError('Policy observation/action contract changed')
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    write_json(root/'provenance.json',dict(source=str(source),source_timesteps=meta['timesteps'],parent=str(parent),
        source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},
        worker_buckets=buckets,training_counts={k:len(v) for k,v in banks.items()},
        validation_counts={k:len(v) for k,v in cases.items()},held_out_counts={k:len(v) for k,v in held.items()},
        all_categories_active_from_first_round=True,categories_never_blocked_by_curriculum_promotion=True,
        partial_scores_separate_from_full=True,source_weights_normalization_preserved=True,
        geometry_and_success_unchanged=True,live_deployment_changed=False,vehicle_commands_sent=False))
    return root/'config.yaml'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',required=True)
    p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(build(a.parent,a.source,a.output),flush=True)


if __name__=='__main__':main()
