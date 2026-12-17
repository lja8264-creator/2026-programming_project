"""Fresh-weight multi-map PPO, guarded imitation and continuous curriculum.

Preparation/short pilots are explicit, inspectable artifacts. Only the launch
command replaces the active offline learner registry; vehicle deployment is
never changed here.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
import numpy as np
import psutil
import torch
from torch import nn
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from .env import load_config
from .learning import load_policy,save_bundle,write_json,train,TrainingSession,fixed_cases,fingerprint
from .guarded_ppo import GuardedPPO,actor_parameters
from .multimap_env import MultiMapParkingEnv
from .generalization_env import GeneralizationParkingEnv
from .parallel_evaluation import evaluate_bundle
from .parking_curriculum import STATE,alive,inhibit_sleep,latest_saved_bundle
from .auto_train import atomic_json

ROOT=Path(__file__).resolve().parents[3]


def write_config(path,c):
    Path(path).write_text(yaml.safe_dump(c,sort_keys=False))


def _dataset(path,norm):
    with np.load(path)as data:values={k:data[k].copy()for k in data.files}
    values['x']=torch.as_tensor(norm.normalize_obs(values['observations'].copy())if norm else values['observations'],dtype=torch.float32)
    values['y']=torch.as_tensor(values['actions'],dtype=torch.long)
    values['probabilities']=torch.as_tensor(values['sampling_weights']/values['sampling_weights'].sum(),dtype=torch.float32)
    return values


def initialize(project,steps=1800):
    project=Path(project).resolve();c=load_config(project/'config.yaml')
    if(project/'initialization.json').exists():return json.loads((project/'initialization.json').read_text())
    reference=json.loads((project/'legacy_reference.json').read_text());source=Path(reference['bundle'])
    original,old_norm=load_policy(source,c);torch.set_num_threads(1)
    base=DummyVecEnv([lambda:MultiMapParkingEnv(c)])
    norm=VecNormalize(base,norm_obs=True,norm_reward=False);norm.training=False
    try:
        # Fresh weights, optimizer and training-only normalization. The warm
        # control keeps its own original calibration and architecture.
        cfg=c['training'];cfg.update(algorithm='guarded_ppo_v1',task_rehearsal=None,demonstration_anchor=None)
        with np.load(project/'demonstrations/train.npz')as archive:
            probabilities=archive['sampling_weights']/archive['sampling_weights'].sum()
            calibration=archive['observations'][np.random.default_rng(cfg['seed']+61).choice(len(probabilities),min(20000,len(probabilities)),replace=True,p=probabilities)]
        norm.obs_rms.update(calibration)
        kwargs=dict(net_arch=cfg['net_arch'],activation_fn=nn.Tanh)
        fresh=GuardedPPO('MlpPolicy',norm,device='cpu',seed=cfg['seed'],
            learning_rate=cfg['learning_rate'],n_steps=cfg['n_steps'],batch_size=cfg['batch_size'],
            n_epochs=cfg['n_epochs'],gamma=cfg['gamma'],gae_lambda=cfg['gae_lambda'],
            ent_coef=cfg['ent_coef'],target_kl=cfg['target_kl'],policy_kwargs=kwargs,verbose=0)
        initial_hash=hashlib.sha256(b''.join(p.detach().numpy().tobytes()for p in fresh.policy.parameters())).hexdigest()
        initial_optimizer_states=len(fresh.policy.optimizer.state)
        save_bundle(fresh,c,project/'random_initial',norm)
        train_data=_dataset(project/'demonstrations/train.npz',norm);dev=_dataset(project/'demonstrations/dev.npz',norm)
        generator=torch.Generator().manual_seed(cfg['seed']+19)
        optimizer=torch.optim.Adam(fresh.policy.parameters(),lr=1e-4)
        best_loss=math.inf;best=None;history=[]
        for iteration in range(1,steps+1):
            indices=torch.multinomial(train_data['probabilities'],256,replacement=True,generator=generator)
            x=train_data['x'][indices];y=train_data['y'][indices]
            heads=fresh.policy.get_distribution(x).distribution
            bc=torch.stack([-h.log_prob(y[:,i])for i,h in enumerate(heads)],dim=1).mean()
            returns=torch.as_tensor(train_data['returns'][indices],dtype=torch.float32).reshape(-1,1)
            value=(fresh.policy.predict_values(x)-returns).square().mean()/100.
            loss=bc+.25*value
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(fresh.policy.parameters(),.5);optimizer.step()
            if iteration%100==0 or iteration==steps:
                with torch.no_grad():
                    heads=fresh.policy.get_distribution(dev['x']).distribution
                    dev_losses=torch.stack([-h.log_prob(dev['y'][:,i])for i,h in enumerate(heads)],dim=1).mean(1)
                    score=float((dev_losses*dev['probabilities']).sum())
                    terminal=torch.as_tensor(dev['terminal_stop'],dtype=torch.bool)
                    stops=float((heads[1].probs.argmax(1)[terminal]==int(np.argmin(np.abs(c['simulation']['action_encoding']['speed'])))).float().mean())
                history.append(dict(iteration=iteration,train_bc_loss=float(bc.detach()),dev_weighted_bc_loss=score,dev_terminal_stop_accuracy=stops))
                if score<best_loss:best_loss=score;best=copy.deepcopy(fresh.policy.state_dict())
                write_json(project/'pretrain_progress.json',dict(iteration=iteration,budget=steps,history=history))
        fresh.policy.load_state_dict(best);fresh.num_timesteps=0
        assert len(fresh.policy.optimizer.state)==initial_optimizer_states==0
        # Fixed probe bank covers all training maps and all task families.
        rng=np.random.default_rng(cfg['seed']+73);terminal=np.flatnonzero(train_data['terminal_stop'])
        other=np.flatnonzero(~train_data['terminal_stop']);chosen=np.r_[rng.choice(terminal,min(768,len(terminal)),replace=False),
            rng.choice(other,min(1280,len(other)),replace=False)]
        guard_path=project/'stability_probes.npz'
        np.savez_compressed(guard_path,**{k:train_data[k][chosen]for k in ['observations','actions','terminal_stop','sampling_weights']})
        rule=dict(dataset=str(guard_path),sha256=hashlib.sha256(guard_path.read_bytes()).hexdigest(),
            reference=str(project/'fresh_initial'),max_kl=.01,allowed_stop_flips=0,
            bc_steps=1,bc_learning_rate=3e-6,batch_size=256)
        cfg['stability_guard']=rule;write_config(project/'config.yaml',c)
        save_bundle(fresh,c,project/'fresh_initial',norm)
        warm_config=copy.deepcopy(c);warm_config['training']['stability_guard']['reference']=str(project/'warm_initial')
        original.num_timesteps=0
        save_bundle(original,warm_config,project/'warm_initial',old_norm)
        write_config(project/'warm_config.yaml',warm_config)
        audit=dict(fresh_neural_initialization=True,inherited_neural_weights=False,fresh_ppo_optimizer_states=initial_optimizer_states,
            source_calibration=None,calibration='New frozen observation statistics from training-only mixture; no validation/test observations',
            random_parameter_sha256=initial_hash,bc_updates=steps,bc_best_dev_loss=best_loss,
            original_reference_success_rate=reference['validation']['aggregate']['success_rate'],
            ppo_environment_steps=0,bc_replay_during_ppo='One separately optimized small update per PPO rollout, followed by actor KL/final-stop backtracking',
            held_out_maps_used=False)
        write_json(project/'initialization.json',audit);return audit
    finally:
        old_norm.close();norm.close()


def balanced_cases(cases,count):
    groups={}
    for case in cases:groups.setdefault((case.get('map_key','main'),case.get('task_group','all')),[]).append(case)
    chosen=[];offset=0
    while len(chosen)<min(count,len(cases)):
        progressed=False
        for rows in groups.values():
            if offset<len(rows):chosen.append(rows[offset]);progressed=True
            if len(chosen)==min(count,len(cases)):return chosen
        if not progressed:break
        offset+=1
    return chosen


def assessment(bundle,c,cases,root,workers=4,legacy=False):
    if not legacy and cases:
        c=copy.deepcopy(c)
        c['multimap_training']['start_stage']=int(cases[0].get('curriculum_stage',0))
    return evaluate_bundle(bundle,c,cases,workers=workers,progress_file=Path(root)/'evaluation_progress.json',
        stage_limit=3,deterministic=True,env_factory=GeneralizationParkingEnv if legacy else MultiMapParkingEnv)


def pilot(project,steps=4096):
    project=Path(project).resolve()
    if(project/'pilot_comparison.json').exists():return json.loads((project/'pilot_comparison.json').read_text())
    manifests=json.loads((project/'validation_manifests.json').read_text());results={}
    for label,config_path in [('fresh',project/'config.yaml'),('warm',project/'warm_config.yaml')]:
        c=load_config(config_path);c['training']['stop_file']=str(project/'PILOT_STOP')
        path=project/f'{label}_pilot';session=TrainingSession()
        try:
            report=train(c,path,steps,manifests['0'],project/f'{label}_initial',env_factory=MultiMapParkingEnv,session=session)
        finally:session.close()
        cases=fixed_cases(manifests['0'])
        result=assessment(path/'final',c,cases,project,workers=4)
        write_json(project/f'{label}_pilot_evaluation.json',result)
        results[label]=dict(metrics=result['aggregate'],maps=result.get('maps',{}),task_groups=result.get('task_groups',{}),
            model=str(path/'final'),additional_ppo_steps=report['environment_steps'],stability_guard=report['stability_guard'])
        write_json(project/'pilot_progress.json',results)
    # The user requested fresh weights. Keep the warm branch as a finite
    # comparison control; never silently relabel inherited weights as fresh.
    results.update(selected='fresh',reason='Fresh-weight run requested; warm pilot is retained as a comparison, not deployed')
    write_json(project/'pilot_comparison.json',results);return results


def curriculum_score(result):
    maps=result.get('maps',{});main=maps.get('main',result['aggregate'])['clean_success_rate']
    others=[v['clean_success_rate']for k,v in maps.items()if k!='main']
    return .75*main+.25*float(np.mean(others)if others else main)


def continuation_bundle(root, previous, fallback):
    """Respect a completed rollback; newest on disk can be a rejected policy."""
    selected=Path(previous.get('resume') or fallback)
    if previous.get('phase') in ('prepared','continuing','stopped') and (selected/'metadata.json').is_file():
        return selected
    active=previous.get('active_run')
    if active and previous.get('maneuver_anchor'):
        report=Path(active)/'maneuver_validation.json'
        if report.is_file() and not json.loads(report.read_text())['decision']['retained']:
            return Path(previous['maneuver_anchor']['bundle'])
    return latest_saved_bundle(root,fallback)


def _compact_history_row(row):
    if not isinstance(row,dict):return row
    out=dict(row)
    for key in ('validation','curriculum_validation','diagnostic_validation','next_stage_preview_validation'):
        val=out.get(key)
        if isinstance(val,dict) and 'episodes' in val:
            out[key]={k:v for k,v in val.items() if k!='episodes'}
    return out


def _bundle_timesteps(bundle):
    meta=Path(bundle)/'metadata.json'
    if not meta.is_file():return -1
    try:return int(json.loads(meta.read_text()).get('timesteps',-1))
    except Exception:return -1


def run(project,controller):
    project,root=Path(project).resolve(),Path(controller).resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'.controller.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    c=load_config(project/'config.yaml');c['training']['stop_file']=str(root/'STOP')
    compact_history=bool(c['training'].get('compact_status_history',False))
    cadence=c['training'].get('controller_evaluation',{})
    quick_every=int(cadence.get('quick_every_rounds',2))
    full_every=int(cadence.get('full_every_rounds',8))
    legacy_every=int(cadence.get('legacy_every_rounds',20))
    if min(quick_every,full_every,legacy_every)<=0 or full_every%quick_every:
        raise ValueError('Invalid controller evaluation cadence')

    manifests=json.loads((project/'validation_manifests.json').read_text())
    state_path=root/'auto_status.json';previous=json.loads(state_path.read_text())if state_path.exists()else{}
    maneuver_rule=c['training'].get('maneuver_retention')
    maneuver_every=int(maneuver_rule.get('every_rounds',full_every)) if maneuver_rule else full_every
    if maneuver_every<1:raise ValueError('Invalid maneuver evaluation cadence')
    rejection_streak=int(previous.get('maneuver_rejection_streak',0))
    acceptance_streak=int(previous.get('maneuver_acceptance_streak',0))
    if maneuver_rule and (maneuver_rule.get('learning_rate_backoff') or maneuver_rule.get('learning_rate_recovery')) and previous.get('effective_learning_rate') is not None:
        resumed_lr=float(previous['effective_learning_rate'])
        rec_rule=maneuver_rule.get('learning_rate_recovery')
        if rec_rule and rec_rule.get('maximum') is not None:resumed_lr=min(resumed_lr,float(rec_rule['maximum']))
        bo_rule=maneuver_rule.get('learning_rate_backoff')
        if bo_rule and bo_rule.get('minimum') is not None:resumed_lr=max(resumed_lr,float(bo_rule['minimum']))
        c['training']['learning_rate']=resumed_lr
    maneuver_anchor=previous.get('maneuver_anchor') or (dict(bundle=maneuver_rule['reference_bundle'],metrics=maneuver_rule['reference_metrics']) if maneuver_rule else None)
    history=previous.get('history',[])
    if compact_history:history=[_compact_history_row(r) for r in history]
    stage=int(previous.get('profile',0));best=previous.get('stage_best',{});streak=int(previous.get('promotion_streak',0));bad=0
    c['multimap_training']['start_stage']=stage
    mix = c['multimap_training'].get('entry_mix')
    mix_level = int(previous.get('entry_mix_level', 0))
    medium_streak = int(previous.get('medium_pass_streak', 0))
    alignment_manifests = mix.get('lower_middle_validation_by_level', []) if mix else []
    alignment_level = int(previous.get('parallel_alignment_level', 0))
    alignment_streak = int(previous.get('parallel_alignment_streak', 0))
    resume=Path(previous.get('resume')or(project/'fresh_pilot/final'))
    if not(resume/'metadata.json').exists():resume=project/'fresh_initial'
    if previous:
        resume=continuation_bundle(root,previous,resume)
        min_anchor=maneuver_rule.get('minimum_anchor') if maneuver_rule else None
        if min_anchor and Path(min_anchor['bundle']).joinpath('metadata.json').is_file():
            min_ts=_bundle_timesteps(min_anchor['bundle'])
            cur_anchor_ts=_bundle_timesteps(maneuver_anchor['bundle']) if maneuver_anchor else -1
            if min_ts>0 and cur_anchor_ts<min_ts:
                maneuver_anchor=dict(bundle=str(min_anchor['bundle']),metrics=dict(min_anchor['metrics']),
                    **(dict(stage_score=float(min_anchor['stage_score'])) if min_anchor.get('stage_score') is not None else {}))
                if _bundle_timesteps(resume)<min_ts:
                    resume=Path(min_anchor['bundle'])
                if min_anchor.get('initial_learning_rate') is not None:
                    c['training']['learning_rate']=float(min_anchor['initial_learning_rate'])
                rejection_streak=0;acceptance_streak=0
            elif min_ts>0 and cur_anchor_ts==min_ts and maneuver_anchor:
                for k,v in min_anchor.get('metrics',{}).items():
                    maneuver_anchor['metrics'].setdefault(k,v)
        c['training']['seed']+=int(json.loads((resume/'metadata.json').read_text())['timesteps']//4096)
    write_config(root/'launch_config.yaml',c)
    session=TrainingSession();number=max([int(p.name.split('_')[1])for p in root.glob('round_[0-9]*')if p.is_dir()]or[0])+1
    stopped=False
    def request_stop(signum,frame):(root/'STOP').touch()
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    def status(phase,**extra):
        atomic_json(state_path,dict(phase=phase,pid=os.getpid(),round=len(history),active_round=number,
            profile=stage,profile_name=['finish','correction','entry','full_outside'][stage],
            updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),history=history,
            stage_best=best,promotion_streak=streak,max_rounds=None,steps_per_round=4096,
            resume=str(resume),stop_file=str(root/'STOP'),
            effective_learning_rate=c['training']['learning_rate'],maneuver_rejection_streak=rejection_streak,
            **(dict(maneuver_acceptance_streak=acceptance_streak) if maneuver_rule and maneuver_rule.get('learning_rate_recovery') else {}),
            **(dict(maneuver_anchor=maneuver_anchor) if maneuver_anchor else {}),
            **(dict(parallel_alignment_level=alignment_level,parallel_alignment_streak=alignment_streak) if alignment_manifests else {}),
            **(dict(entry_mix_level=mix_level,medium_pass_streak=medium_streak) if mix else {}),**extra))
    try:
        while not(root/'STOP').exists() and not(root/'RELOAD').exists():
            round_stage,round_mix_level,round_alignment_level=stage,mix_level,alignment_level
            c['multimap_training']['start_stage']=stage
            if mix:
                c['multimap_training']['entry_mix_level'] = mix_level
            if alignment_manifests:
                c['multimap_training']['parallel_alignment_level'] = alignment_level
            current_cases=fixed_cases(manifests[str(stage)])
            folder=root/f'round_{number:03d}'
            status('training',active_run=str(folder));atomic_json(root/'latest_run.json',dict(run=str(folder),round=number,profile=stage))
            benchmark=train(c,folder,4096,manifests[str(stage)],resume,env_factory=MultiMapParkingEnv,session=session)
            resume=folder/'final'
            row=dict(round=number,profile=stage,bundle=str(resume),steps=benchmark['environment_steps'],validation=None,
                diagnostic_validation=None,evaluation_kind='none',stability_guard=benchmark['stability_guard'])
            if(root/'STOP').exists()or(root/'RELOAD').exists()or benchmark.get('stop_reason'):
                history.append(_compact_history_row(row) if compact_history else row);break
            if number%quick_every==0:
                full=number%full_every==0;cases=current_cases if full else balanced_cases(current_cases,36)
                status('validating'if full else'validating_quick',active_run=str(folder))
                with session.evaluation_guard(root/'evaluation_continuity.json'):
                    result=assessment(resume,c,cases,root,workers=c['training']['evaluation_workers'])
                write_json(folder/'curriculum_validation.json',result)
                row.update(curriculum_validation=result,evaluation_kind='stage_full'if full else'quick',
                    diagnostic_validation=None if full else result)
                if full:
                    score=curriculum_score(result);entry=best.get(str(stage));retention_ok=True
                    prior_results={}
                    for earlier in range(stage):
                        prior_cases=balanced_cases(fixed_cases(manifests[str(earlier)]),36)
                        with session.evaluation_guard(root/'evaluation_continuity.json'):
                            retained=assessment(resume,c,prior_cases,root,workers=c['training']['evaluation_workers'])
                        prior_results[str(earlier)]=retained['aggregate']
                        retention_ok &=retained['aggregate']['clean_success_rate']>=.7
                    if stage<3 and (mix or c['multimap_training'].get('next_stage_probability',0.)>0.):
                        status('validating_preview',active_run=str(folder),evaluation_scope='next_curriculum_stage')
                        with session.evaluation_guard(root/'evaluation_continuity.json'):
                            preview=assessment(resume,c,fixed_cases(manifests[str(stage+1)]),root,
                                workers=c['training']['evaluation_workers'])
                        write_json(folder/'next_stage_validation.json',preview)
                        row['next_stage_preview_validation']=preview
                    map_values=result.get('maps',{});family_values=result.get('task_groups',{})
                    val_maps=[v['clean_success_rate'] for k,v in map_values.items() if k.startswith('validation_map_')]
                    val_clean=float(np.mean(val_maps)) if val_maps else None
                    main_ok=entry is None or map_values['main']['clean_success_rate']>=entry['main_clean']-.05
                    val_ok=entry is None or val_clean is None or entry.get('val_clean') is None or val_clean>=entry['val_clean']-.05
                    general_ok=all(v['clean_success_rate']>=.5 for k,v in map_values.items()if k.startswith('validation_map_'))
                    if retention_ok and main_ok and val_ok and(entry is None or score>entry['score']+1e-6):
                        best[str(stage)]=dict(bundle=str(resume),score=score,main_clean=map_values['main']['clean_success_rate'],
                            **(dict(val_clean=val_clean) if val_clean is not None else {}))
                        bad=0
                    elif entry and(score<entry['score']-.05 or not retention_ok or (val_clean is not None and entry.get('val_clean') is not None and val_clean<entry['val_clean']-.08)):bad+=1
                    else:bad=0
                    row.update(stage_score=score,previous_skill_retention=prior_results,retention_passed=bool(retention_ok),rolled_back=False,
                        **(dict(heldout_map_clean=val_clean) if val_clean is not None else {}))
                    if bad>=2 and str(stage)in best:
                        resume=Path(best[str(stage)]['bundle']);row['rolled_back']=True;bad=0
                    if mix and stage >= 2:
                        checks = [('medium',mix['validation'])]
                        if 'upper_middle_validation' in mix:
                            checks.append(('upper_middle',mix['upper_middle_validation']))
                        if alignment_manifests:
                            checks.append(('lower_middle',alignment_manifests[alignment_level]))
                        passed_tiers = retention_ok and not row['rolled_back']
                        for tier,manifest in checks:
                            status('validating_'+tier,active_run=str(folder))
                            with session.evaluation_guard(root/'evaluation_continuity.json'):
                                scorecard = assessment(folder/'final',c,fixed_cases(manifest),root,
                                                       workers=c['training']['evaluation_workers'])
                            write_json(folder/(tier+'_validation.json'),scorecard)
                            row[tier+'_clean_success'] = scorecard['aggregate']['clean_success_rate']
                            if tier == 'lower_middle':
                                if c['multimap_training'].get('exclude_parallel_targets', False):
                                    continue
                                clean = scorecard['task_groups']['parallel']['clean_success_rate']
                                row.update(parallel_alignment_level=alignment_level,parallel_aligned_clean_success=clean)
                                alignment_streak = alignment_streak+1 if clean >= .75 and not row['rolled_back'] else 0
                                if alignment_streak >= 2 and alignment_level < len(alignment_manifests)-1:
                                    alignment_level += 1
                                    alignment_streak = 0
                                continue
                            req_groups = ('angled','ordinary') if c['multimap_training'].get('exclude_parallel_targets', False) else ('angled','ordinary','parallel')
                            passed_tiers &= all(scorecard['task_groups'][group]['clean_success_rate'] >= .7
                                                for group in req_groups if group in scorecard['task_groups'])
                        medium_streak = medium_streak+1 if passed_tiers else 0
                        row['entry_mix_level'] = mix_level
                        if medium_streak >= 2 and mix_level < 3:
                            mix_level += 1
                            medium_streak = 0
                            row['next_entry_mix_level'] = mix_level
                    checked_families = ({k: v for k, v in family_values.items() if k != 'parallel'}
                                        if c['multimap_training'].get('exclude_parallel_targets', False) else family_values)
                    agg_rate = (float(np.mean([r['reason']=='success' and not r.get('line_crossings',0)
                                               for r in result['episodes'] if r.get('parking_style')!='parallel']))
                                if c['multimap_training'].get('exclude_parallel_targets', False) and result.get('episodes')
                                else result['aggregate']['clean_success_rate'])
                    passed=(agg_rate>=.8 and all(v['clean_success_rate']>=.7 for v in checked_families.values())and general_ok and retention_ok)
                    streak=streak+1 if passed else 0
                    if streak>=2 and stage<3:
                        stage+=1;streak=0;bad=0
                        session.base.env_method('queue_curriculum_stage',stage)
                        row['promoted_to_stage']=stage
            if maneuver_rule and number%maneuver_every==0:
                from .maneuver_monitor import metrics as maneuver_metrics,decision as maneuver_decision
                status('validating_maneuvers',active_run=str(folder))
                with session.evaluation_guard(root/'evaluation_continuity.json'):
                    checked=assessment(folder/'final',c,fixed_cases(maneuver_rule['manifest']),root,
                                       workers=c['training']['evaluation_workers'])
                observed=maneuver_metrics(checked['episodes'],
                                          rear_breakdown=bool(maneuver_rule.get('ignore_parallel',False)))
                verdict=maneuver_decision(observed,maneuver_anchor['metrics'],maneuver_rule)
                write_json(folder/'maneuver_validation.json',dict(metrics=observed,decision=verdict,evaluation=checked))
                row['maneuver_retention']=dict(metrics=observed,**verdict)
                if not verdict['retained']:
                    resume=Path(maneuver_anchor['bundle']);row['rolled_back']=True
                    row['rollback_reason']='maneuver_retention';best.pop(str(stage),None)
                    if stage!=round_stage:session.base.env_method('queue_curriculum_stage',round_stage)
                    stage,mix_level,alignment_level=round_stage,round_mix_level,round_alignment_level
                    row.pop('promoted_to_stage',None);row.pop('next_entry_mix_level',None)
                    bad=0;streak=0;medium_streak=0;alignment_streak=0
                    rejection_streak+=1;acceptance_streak=0
                    from .maneuver_monitor import learning_rate_after_rejections
                    old_rate=c['training']['learning_rate']
                    new_rate=learning_rate_after_rejections(old_rate,rejection_streak,maneuver_rule)
                    if new_rate<old_rate:
                        c['training']['learning_rate']=new_rate;rejection_streak=0
                        row['learning_rate_adjustment']=dict(previous=old_rate,current=new_rate,reason='repeated_maneuver_regressions')
                else:
                    rejection_streak=0
                    stage_gain=maneuver_rule.get('promote_on_stage_score_gain')
                    anchor_score=maneuver_anchor.get('stage_score')
                    sw_key = ('rear_switches' if maneuver_rule.get('ignore_parallel', False)
                              and 'rear_switches' in observed and 'rear_switches' in maneuver_anchor['metrics']
                              else 'switches')
                    stage_improved=(stage_gain is not None and row.get('evaluation_kind')=='stage_full'
                        and row.get('retention_passed',False) and not row.get('rolled_back',False)
                        and row.get('stage_score') is not None
                        and (anchor_score is None or float(row['stage_score'])>=float(anchor_score)+float(stage_gain))
                        and observed[sw_key]<=max(maneuver_anchor['metrics'][sw_key]+10,
                            maneuver_anchor['metrics'][sw_key]*float(maneuver_rule.get('promote_switch_ratio',1.15))))
                    if (verdict['promote'] or stage_improved) and not row.get('rolled_back',False):
                        maneuver_anchor=dict(bundle=str(folder/'final'),metrics=observed,
                            **(dict(stage_score=float(row['stage_score'])) if row.get('stage_score') is not None else
                               (dict(stage_score=float(anchor_score)) if anchor_score is not None else {})))
                        if stage_improved and not verdict['promote']:
                            row['maneuver_retention']['promote']=True
                            row['maneuver_retention']['promote_reason']='stage_score_improved'
                    if not row.get('rolled_back',False):
                        acceptance_streak+=1
                        from .maneuver_monitor import learning_rate_after_acceptance
                        old_rate=c['training']['learning_rate']
                        new_rate=learning_rate_after_acceptance(old_rate,acceptance_streak,maneuver_rule)
                        if new_rate>old_rate:
                            c['training']['learning_rate']=new_rate;acceptance_streak=0
                            row['learning_rate_adjustment']=dict(previous=old_rate,current=new_rate,reason='sustained_maneuver_retention')
                    else:
                        acceptance_streak=0
            if number%legacy_every==0:
                legacy=load_config(project/'legacy_config.yaml');legacy_cases=fixed_cases(legacy['auto_training']['profiles'][0]['validation'])
                status('validating',active_run=str(folder),evaluation_scope='legacy_primary_400')
                with session.evaluation_guard(root/'evaluation_continuity.json'):
                    result=assessment(resume,legacy,legacy_cases,root,workers=c['training']['evaluation_workers'],legacy=True)
                write_json(folder/'legacy_validation.json',result);row['validation']=result
                baseline=json.loads((project/'legacy_reference.json').read_text())
                retained=[]
                for path in legacy['auto_training'].get('retention_manifests',[]):retained.extend(fixed_cases(path))
                with session.evaluation_guard(root/'evaluation_continuity.json'):
                    keep=assessment(resume,legacy,retained,root,workers=c['training']['evaluation_workers'],legacy=True)
                write_json(folder/'legacy_retention.json',keep)
                old=baseline.get('retained',{});passed=bool(old)and result['aggregate']['clean_success_rate']>=baseline['validation']['aggregate']['clean_success_rate']and all(
                    keep['targets'].get(key,{}).get('success_rate',0)>=value['success_rate']for key,value in old.get('targets',{}).items())
                row['legacy_reference_passed']=passed
                if passed:atomic_json(root/'best_full_manoeuvre.json',dict(bundle=str(resume),validation=result['aggregate'],retention=keep['aggregate']))
            history.append(_compact_history_row(row) if compact_history else row);atomic_json(root/'history.json',history);number+=1
            status('continuing',active_run=str(folder))
        last_run=json.loads((root/'latest_run.json').read_text())['run']if(root/'latest_run.json').exists()else None
        status('stopped',active_run=last_run)
    except BaseException as error:
        (root/f'error_{int(time.time())}.txt').write_text(traceback.format_exc());status('failed',error=str(error));raise
    finally:session.close();fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


def _latest_activity_mtime(root):
    mtimes=[]
    for name in ('auto_status.json','evaluation_progress.json','latest_run.json'):
        p=root/name
        if p.exists():
            try:mtimes.append(p.stat().st_mtime)
            except OSError:pass
    return max(mtimes) if mtimes else time.time()


def _terminate_tree(pid, *, hard=False):
    try:
        parent=psutil.Process(pid)
        procs=parent.children(recursive=True)+[parent]
        for p in procs:
            try:
                if hard:p.kill()
                else:p.terminate()
            except psutil.Error:pass
        if not hard:
            _,alive_procs=psutil.wait_procs(procs,timeout=5)
            for p in alive_procs:
                try:p.kill()
                except psutil.Error:pass
    except psutil.Error:
        pass


def supervise(project,controller,*,hang_timeout_s=900):
    root=Path(controller);failures=[]
    while not(root/'STOP').exists():
        (root/'RELOAD').unlink(missing_ok=True)
        (root/'RELOAD_NOW').unlink(missing_ok=True)
        command=[sys.executable,'-m',__spec__.name,'run','--project',str(project),'--controller',str(root)]
        child=subprocess.Popen(command,cwd=ROOT)
        started=time.time()
        atomic_json(root/'supervisor.json',dict(pid=os.getpid(),child_pid=child.pid,restarts=len(failures),reload_supported=True))
        forced_reload=False
        while child.poll() is None:
            if (root/'RELOAD_NOW').exists():
                (root/'RELOAD_NOW').unlink(missing_ok=True)
                _terminate_tree(child.pid,hard=True)
                forced_reload=True
                break
            last_act=max(started,_latest_activity_mtime(root))
            if hang_timeout_s and time.time()-last_act>hang_timeout_s:
                print(f'[supervisor] child {child.pid} stalled >{hang_timeout_s}s; restarting',flush=True)
                _terminate_tree(child.pid,hard=True)
                forced_reload=True
                break
            time.sleep(2)
        code=child.wait()
        if forced_reload:
            (root/'STOP').unlink(missing_ok=True)
            (root/'RELOAD').unlink(missing_ok=True)
            time.sleep(1)
            continue
        if (root/'STOP').exists():return
        if (root/'RELOAD').exists():
            (root/'RELOAD').unlink(missing_ok=True)
            time.sleep(1)
            continue
        if code==0:return
        now=time.time();failures=[t for t in failures if now-t<3600]+[now]
        if len(failures)>=3:
            atomic_json(root/'supervisor_failure.json',dict(exit_code=code,failures=failures,reason='Three failures in one hour; inspect error logs'))
            return
        time.sleep(15)


def launch(project):
    project=Path(project).resolve();STATE.mkdir(parents=True,exist_ok=True)
    with(STATE/'launcher.lock').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        old=json.loads((STATE/'job.json').read_text())if(STATE/'job.json').exists()else None
        if old and alive(old):
            if old.get('project')==str(project):print('Already running: '+old['controller'],flush=True);return
            raise RuntimeError('Existing learner must finish saving before the fresh run is launched')
        if not(project/'pilot_comparison.json').exists():raise RuntimeError('Complete the preparation and pilots before launch')
        backup=project/'before_activation'
        if not backup.exists():
            backup.mkdir()
            for name in ['job.json','training_project.json','viewer_job.json','latest_controller.json']:
                if(STATE/name).exists():shutil.copy2(STATE/name,backup/name)
        root=project/'continuous';root.mkdir(exist_ok=True)
        (root/'STOP').unlink(missing_ok=True)
        command=[sys.executable,'-m',__spec__.name,'supervise','--project',str(project),'--controller',str(root)]
        command,inhibited=inhibit_sleep(command)
        env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with(root/'controller.log').open('a')as stream:process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        psutil.Process(process.pid).nice(10)
        job=dict(pid=process.pid,created_at=psutil.Process(process.pid).create_time(),controller=str(root),command=command,
            module=__spec__.name,project=str(project),sleep_inhibited=inhibited,scope='Offline Gym only')
        atomic_json(STATE/'job.json',job);atomic_json(STATE/'latest_controller.json',dict(controller=str(root)))
        atomic_json(STATE/'training_project.json',dict(module=__spec__.name,config=str(project/'config.yaml'),initial_bundle=str(project/'fresh_pilot/final')))
        atomic_json(project/'activation.json',job);print(json.dumps(job,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['initialize','pilot','launch','run','supervise'])
    p.add_argument('--project',required=True);p.add_argument('--controller');p.add_argument('--bc-updates',type=int,default=1800)
    args=p.parse_args()
    if args.command=='initialize':print(json.dumps(initialize(args.project,args.bc_updates),indent=2))
    elif args.command=='pilot':print(json.dumps(pilot(args.project),indent=2))
    elif args.command=='launch':launch(args.project)
    elif args.command=='run':run(args.project,args.controller)
    else:supervise(args.project,args.controller)


if __name__=='__main__':main()
