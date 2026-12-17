"""Separate PPO curriculum for real-map parallel targets; no runtime planner."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .generalization_training import valid_reset,perturb
from .geometry import rotation,wrap,intersects,box
from .model import footprint
from .learning import fingerprint,write_json
from .auto_train import apply_profile


def key(row):
    return (row['bay_index'],*[round(float(row['state'][k]),8) for k in ('x','y','yaw','gear')])


def build(parent,source,output):
    parent=Path(parent).resolve();source=Path(source).resolve();root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve existing runs: choose a new project')
    c=load_config(parent/'config.yaml');original=load_config(source/'config.yaml')
    meta=json.loads((source/'metadata.json').read_text())
    if fingerprint(c)!=fingerprint(original):raise ValueError('Resume observation/action contract differs')
    if hashlib.sha256((source/'model.zip').read_bytes()).hexdigest()!=meta['model_sha256']:
        raise ValueError('Source checkpoint hash mismatch')
    root.mkdir(parents=True);shutil.copytree(source,root/'warm_start')
    previous=json.loads((parent/'activation.json').read_text())['controller']
    # Use actual saved training anchors, not validation outcomes or held-out data.
    training=original['direct_ppo']['training_starts']
    parallel_ids=[b['id'] for b in c['layout']['bays'] if b.get('parking_style')=='parallel']
    ordinary=[copy.deepcopy(r) for r in training if c['layout']['bays'][r['bay_index']]['id'] not in parallel_ids]
    ordinary_ids=sorted({c['layout']['bays'][r['bay_index']]['id'] for r in ordinary})
    if len(parallel_ids)!=4 or len(ordinary_ids)!=17:raise ValueError('Unexpected parallel/ordinary catalog')
    write_json(root/'ordinary_starts.json',dict(starts=ordinary))
    c['training_rehearsal']=dict(start_bank=str(root/'ordinary_starts.json'),target_ids=ordinary_ids,
        allocation='Three of four workers focus on parallel parking; one retains ordinary parking')
    c['direct_ppo']['focus_worker_fraction']=.75
    c['training'].update(learning_rate=3e-5,ent_coef=.01,num_envs=4,evaluation_workers=2,
        total_rollout_steps=2048,n_steps=512,freeze_obs_normalization=True,checkpoint_every=2048)
    if c['training'].get('demonstration_anchor'):
        c['training']['demonstration_anchor'].update(coefficient=.02,steps=2)
    c['unproductive_stop_training'].update(stall_timeout_s=15.,stall_failure_penalty=-8.,stall_target_ids=parallel_ids)
    c['speed_profile_training']=dict(warm_start=str(root/'warm_start'))
    c['training']['stop_file']=str(root/'STOP')
    env=ParkingEnv(c);seen=set();profiles=[];scopes={}
    def sample(target,stage,count,seed):
        rng=np.random.default_rng(seed);index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==target)
        bay=c['layout']['bays'][index];turn=rotation(bay['yaw'])
        goal=np.array([bay['x'],bay['y']])-turn@[(c['vehicle']['front']-c['vehicle']['rear'])/2,0.]
        boundary=np.array(bay['polygon']);edge=int(bay['entrance_edge'])
        outward=((boundary[edge]+boundary[(edge+1)%4])/2-[bay['x'],bay['y']])@turn
        side=1. if outward[1]>=0 else -1.
        anchors=[r for r in training if r['bay_index']==index];rows=[]
        for _ in range(max(10000,count*300)):
            if stage=='full':
                row=perturb(anchors[int(rng.integers(len(anchors)))],rng,.3,6.)
                row['start_kind']='parallel_full_outside'
            else:
                x,y,angle=(rng.uniform(-.45,.7),side*rng.uniform(.03,.5),rng.uniform(-.12,.12)) if stage=='finish' else (
                    rng.uniform(-1.2,3.),side*rng.uniform(.25,1.3),rng.uniform(-.4,.4))
                xy=goal+turn@np.array([x,y])
                row=dict(stage=3,bay_index=index,start_kind='parallel_'+stage,
                    state=dict(x=float(xy[0]),y=float(xy[1]),yaw=wrap(bay['yaw']+float(angle)),
                               speed=0.,steer=0.,gear=-1))
            if key(row) in seen or not valid_reset(env,row) or env.parking_geometry():continue
            distance=env.errors()[0]
            if stage=='finish' and not .25<distance<1.:continue
            if stage=='entry' and not .8<distance<3.5:continue
            if stage=='full' and intersects(footprint(env.state,env.c),box(env.bay)):continue
            seen.add(key(row));rows.append(row)
            if len(rows)==count:return rows
        raise ValueError(f'Insufficient physical {target}/{stage} starts: {len(rows)}')
    try:
        for n,(stage,jitter,angle) in enumerate([('finish',.04,1.),('entry',.15,3.),('full',.35,8.)]):
            folder=root/stage;folder.mkdir();train=[];valid=[];held=[]
            for i,target in enumerate(parallel_ids):
                train+=sample(target,stage,32,210000000+n*10000+i*100)
                valid+=sample(target,stage,25,220000000+n*10000+i*100)
                held+=sample(target,stage,25,230000000+n*10000+i*100)
                print(stage,target,'train=32 validation=25 held_out=25',flush=True)
            bank=folder/'starts.json';write_json(bank,dict(starts=train))
            scope='Complete parking from wholly outside bay' if stage=='full' else 'Partial recovery; not evidence of full parallel parking'
            for split,rows in [('validation',valid),('held_out',held)]:
                cases=[]
                for i,row in enumerate(rows):
                    row=copy.deepcopy(row);row['randomize_guard']=True
                    cases.append(dict(name=f'parallel_{stage}_{split}_{i:03d}',seed=240000000+n*10000+i+(5000 if split=='held_out' else 0),
                        stage=3,options=row))
                write_json(folder/(split+'.json'),dict(split=split,scope=scope,cases=cases))
            rule=dict(schema='parking_generalization_v1',focus_targets=parallel_ids,position_jitter_m=jitter,
                yaw_jitter_deg=angle,rehearsal_position_jitter_m=.2,rehearsal_yaw_jitter_deg=3.,
                park_start_probability=.1 if stage!='full' else .25,live_speed_deadband_mps=.01,
                require_unfinished=True,require_outside_bay=stage=='full')
            profiles.append(dict(name='parallel_'+stage,target_ids=parallel_ids,start_bank=str(bank),
                validation=str(folder/'validation.json'),held_out=str(folder/'held_out.json'),
                generalization_training=rule,simulation=dict(horizon=180.)))
            scopes[stage]=scope
        # Preserve the exact prior ordinary cases; do not allow focus gains to hide regressions.
        retained=json.loads((parent/'retention.json').read_text())['cases']
        retained=[x for x in retained if c['layout']['bays'][x['options']['bay_index']]['id'] in ordinary_ids]
        old_focus=json.loads((parent/'nearby/validation.json').read_text())['cases']
        retained+=copy.deepcopy(old_focus[::10])
        write_json(root/'ordinary_retention.json',dict(split='validation',cases=retained))
        full=json.loads((root/'full/validation.json').read_text())
        comparison=[]
        for target in parallel_ids:
            comparison += [x for x in full['cases'] if c['layout']['bays'][x['options']['bay_index']]['id']==target][:5]
        write_json(root/'full_comparison.json',dict(split='validation',scope=scopes['full'],cases=comparison))
        auto=c['auto_training'];auto.update(profiles=profiles,start_profile=0,steps_per_round=4096,
            retention_manifests=[str(root/'ordinary_retention.json')],comparison_manifests=[str(root/'full_comparison.json')],
            resume_best={},resume_promotion_streak=0,resume_stale_rounds=0,resume_zero_success_rounds=0,
            resume_steering_limit_rounds=0,retention_cases_per_profile=16,retention_stratify_styles=True,validate_baseline=True)
        apply_profile(c,profiles[0])
        if fingerprint(c)!=fingerprint(original):raise ValueError('Policy contract changed')
        (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
        write_json(root/'provenance.json',dict(source=str(source),source_timesteps=meta['timesteps'],parent=str(parent),
            source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},
            previous_controller=previous,parallel_targets=parallel_ids,ordinary_targets=ordinary_ids,
            worker_allocation=[3,1],curriculum_scopes=scopes,continuous_resampling=True,
            stage_train_count=128,stage_validation_count=100,stage_held_out_count=100,
            ordinary_retention_count=len(retained),no_already_parked_resets=True,
            source_weights_and_normalization_preserved=True,source_heads_not_reset=True,
            stalled_attempt='Only parallel virtual episodes fail after 15s unproductive ready-to-drive waiting; -8 terminal reward',
            geometry_and_success_unchanged=True,live_deployment_changed=False,vehicle_commands_sent=False))
        return root/'config.yaml'
    finally:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',required=True)
    p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(build(a.parent,a.source,a.output),flush=True)


if __name__=='__main__':main()
