"""Bounded automatic PPO rounds with validation-based difficulty and plateau detection."""
import copy
from datetime import datetime,timezone
import fcntl
import json
import os
import itertools
from pathlib import Path
import traceback
import yaml
from contextlib import nullcontext
from .env import load_config
from .learning import train,load_policy,evaluate,fixed_cases,write_json,TrainingSession
from .aisle_starts import apply_start_profile


def atomic_json(path,data):
    path=Path(path);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def focus_metrics(result):
    return result['stages'].get('3',result['aggregate'])


def better(current,previous):
    if previous is None:return True
    if current['success_rate']>previous['success_rate']+.01:return True
    if current['success_rate']<previous['success_rate']-.001:return False
    if 'mean_line_contact_seconds' in current and 'mean_line_contact_seconds' in previous:
        delta=current['mean_line_contact_seconds']-previous['mean_line_contact_seconds']
        if delta<-.1 and current['mean_position_error']<=previous['mean_position_error']+.1:return True
        if delta>.1:return False
    center=current.get('mean_success_center_error_m');old_center=previous.get('mean_success_center_error_m')
    if center is not None and old_center is not None:
        if center<old_center-.005 and current['mean_position_error']<=previous['mean_position_error']+.1:return True
    return (current['success_rate']>previous['success_rate']+.01 or
            current['success_rate']>=previous['success_rate']-.001 and
            current['mean_position_error']<previous['mean_position_error']-.1)


def selection_better(current,previous,metric='success_rate'):
    if metric=='success_rate':return better(current,previous)
    if metric!='clean_success_rate':raise ValueError('Unknown model selection metric')
    if previous is None:return True
    delta=current['clean_success_rate']-previous['clean_success_rate']
    if abs(delta)>1e-6:return delta>0
    # With equal clean success, do not trade more line violations for raw success.
    if current.get('line_violation_rate',0)>previous.get('line_violation_rate',0)+1e-6:return False
    return better(current,previous)


def retention_not_worse(current,previous,allowed_drop,per_target=False):
    if previous is None:return True
    if current is None:return False
    passed=current['aggregate']['success_rate']+allowed_drop+1e-9>=previous['aggregate']['success_rate']
    if per_target:
        old=previous.get('targets',{});new=current.get('targets',{})
        passed=passed and bool(old) and set(old)<=set(new) and all(
            new[key]['success_rate']+allowed_drop+1e-9>=value['success_rate'] for key,value in old.items())
    return bool(passed)


def meaningfully_worse(current,previous,retained,old_retained,auto):
    if previous is None:return False
    key=auto.get('selection_metric','success_rate')
    return (current[key]<previous[key]-auto.get('rollback_success_drop',.2)-1e-9 or
            not retention_not_worse(retained,old_retained,auto.get('rollback_retention_drop',.25),
                                   auto.get('selection_retention_per_target',False)))


def plateau_diagnosis(result,round_path):
    metrics=focus_metrics(result)
    switches=metrics.get('mean_gear_switches',0)
    return dict(scope='validation diagnosis; hypotheses require separate experiments',
                success_rate=metrics['success_rate'],position_error_m=metrics['mean_position_error'],
                timeout_rate=metrics.get('timeout_rate'),gear_switches=switches,
                line_violation_rate=metrics.get('line_violation_rate'),
                line_contact_seconds=metrics.get('mean_line_contact_seconds'),
                checks=['Inspect start_states.jsonl and reward_terms.csv',
                        'Check target observation scales and action saturation',
                        'Compare forward/reverse exposure and repeated gear requests',
                        'Check delayed success credit and temporary goal-distance increases',
                        'Confirm collision/termination and aisle geometry before adding steps'],
                round=str(round_path),reward_not_automatically_rewritten=True)


def apply_profile(config,profile):
    apply_start_profile(config,profile)
    if 'generalization_training' in profile:
        config['generalization_training']=copy.deepcopy(profile['generalization_training'])
    if 'demonstration_anchor' in profile:
        config['training']['demonstration_anchor']=copy.deepcopy(profile['demonstration_anchor'])
    if 'start_bank' in profile:
        bank=json.loads(Path(profile['start_bank']).read_text())['starts']
        if not bank:raise ValueError('Empty curriculum start bank')
        targets=profile['target_ids']
        if any(config['layout']['bays'][row['bay_index']]['id'] not in targets for row in bank):
            raise ValueError('Start bank contains a target outside its curriculum profile')
        if config.get('training_rehearsal'):
            from .training_rehearsal import attach_rehearsal
            bank,training_targets,pools=attach_rehearsal(config,bank,targets)
            config['direct_ppo']['scenario_worker_pools']=pools
            targets=training_targets
        config['direct_ppo'].update(training_starts=bank,target_ids=targets)
    return config


def promotion_passed(result,retention,lines_passed,auto,targets=None):
    passed=focus_metrics(result)['success_rate']>=auto['promotion_success'] and retention and lines_passed
    for field,setting in [('styles','promotion_style_success'),('regions','promotion_region_success'),('targets','promotion_target_success'),('task_groups','promotion_task_group_success')]:
        if setting in auto:
            values=result.get(field,{})
            passed=passed and bool(values) and all(v['success_rate']>=auto[setting] for v in values.values())
            if field=='targets' and targets is not None:passed=passed and set(values)==set(targets)
    return bool(passed)


def evaluation_kind(number,auto):
    """Quick checks are diagnostic; only full checks drive policy selection."""
    full=auto.get('full_evaluation_every',1);quick=auto.get('quick_evaluation_every',0)
    if (isinstance(full,bool) or not isinstance(full,int) or full<1 or
            isinstance(quick,bool) or not isinstance(quick,int) or quick<0):
        raise ValueError('Invalid evaluation cadence')
    if number%full==0:return 'full'
    if quick and number%quick==0:return 'quick'
    return 'none'


def quick_cases(cases,count):
    if isinstance(count,bool) or not isinstance(count,int) or count<1:raise ValueError('Invalid quick evaluation count')
    groups={}
    for case in cases:groups.setdefault(case.get('task_group',str(case['stage'])),[]).append(case)
    if count<len(groups):raise ValueError('Quick evaluation must include every task group')
    chosen=[];offset=0
    while len(chosen)<min(count,len(cases)):
        for rows in groups.values():
            if offset<len(rows):chosen.append(rows[offset])
            if len(chosen)==min(count,len(cases)):return chosen
        offset+=1
    return chosen


def run_auto(config_path,output,resume=None):
    resume=str(resume) if resume is not None else None
    base=load_config(config_path);auto=base['auto_training'];root=Path(output).resolve()
    profiles=auto['profiles'];limit=auto['max_rounds'];max_rounds=None if limit is None else int(limit);steps=int(auto['steps_per_round'])
    evaluation_kind(1,auto)
    if not profiles or (max_rounds is not None and max_rounds<=0) or steps<=0:raise ValueError('Invalid automatic training limits')
    resume_strategy=auto.get('resume_strategy','best')
    plateau_action=auto.get('plateau_action','stop')
    if resume_strategy not in ('latest','best'):raise ValueError('Invalid resume strategy')
    if auto.get('selection_metric','success_rate') not in ('success_rate','clean_success_rate'):
        raise ValueError('Invalid selection metric')
    if plateau_action not in ('report','stop'):raise ValueError('Invalid plateau action')
    keep_episodes=auto.get('preserve_episode_across_rounds',False)
    if not isinstance(keep_episodes,bool):raise ValueError('Invalid episode continuity setting')
    root.mkdir(parents=True,exist_ok=True)
    lock=(root/'.controller.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close();raise RuntimeError('Automatic training already running for this output')
    if (root/'auto_status.json').exists():
        lock.close();raise ValueError('Use a new output directory; previous controller results are preserved')
    history=[];profile=int(auto.get('start_profile',0));streak=int(auto.get('resume_promotion_streak',0));stale=int(auto.get('resume_stale_rounds',0))
    best={int(k):v for k,v in auto.get('resume_best',{}).items()};current=resume;decision='budget_complete';bad_rounds=0
    if not 0<=profile<len(profiles):raise ValueError('Unknown starting curriculum profile')
    zero_success_rounds=int(auto.get('resume_zero_success_rounds',0));steering_limit_rounds=int(auto.get('resume_steering_limit_rounds',0))
    initial_metadata=Path(resume)/'metadata.json' if resume else None
    cumulative_steps=json.loads(initial_metadata.read_text())['timesteps'] if initial_metadata is not None and initial_metadata.exists() else 0
    cumulative_steps=max(cumulative_steps,int(base['training'].get('resume_timestep_floor',0)))
    stop=root/'STOP'
    session=TrainingSession() if keep_episodes else None
    def status(phase,**extra):
        data=dict(phase=phase,pid=os.getpid(),updated_at=datetime.now(timezone.utc).isoformat(),
                  round=len(history),profile=profile,profile_name=profiles[profile]['name'],
                  max_rounds=max_rounds,steps_per_round=steps,stop_file=str(stop),history=history,
                  promotion_streak=streak,stale_rounds=stale,zero_success_rounds=zero_success_rounds,
                  steering_limit_rounds=steering_limit_rounds,
                  resume_strategy=resume_strategy,plateau_action=plateau_action,**extra)
        if 'method_start_timesteps' in auto:data['method_environment_steps']=max(0,cumulative_steps-auto['method_start_timesteps'])
        atomic_json(root/'auto_status.json',data)
    def assessment(bundle,config,cases):
        with session.evaluation_guard(root/'evaluation_continuity.json') if session is not None else nullcontext():
            workers=int(config['training'].get('evaluation_workers',1))
            factory={}
            if config.get('generalization_training'):
                from .generalization_env import GeneralizationParkingEnv
                factory['env_factory']=GeneralizationParkingEnv
            if workers>1:
                from .parallel_evaluation import evaluate_bundle
                return evaluate_bundle(bundle,config,cases,workers=workers,progress_file=root/'evaluation_progress.json',
                    stage_limit=3,deterministic=config['training'].get('eval_deterministic',False),**factory)
            model,norm=load_policy(bundle,config)
            try:return evaluate(model,config,cases,norm,stage_limit=3,deterministic=config['training'].get('eval_deterministic',False),**factory)
            finally:
                if norm is not None:norm.close()
    status('starting',resume=resume)
    (root/'controller_config.yaml').write_text(yaml.safe_dump(base,sort_keys=False))
    try:
        numbers=itertools.count(1) if max_rounds is None else range(1,max_rounds+1)
        for number in numbers:
            if stop.exists():status('stopped',resume=current);return
            config=copy.deepcopy(base);config.pop('auto_training',None)
            apply_profile(config,profiles[profile])
            config['training'].update(stop_file=str(stop),seed=int(base['training']['seed'])+(101 if keep_episodes else number*101),
                                      curriculum=False,eval_every=steps+config['training']['n_steps']+1,
                                      resume_timestep_floor=cumulative_steps)
            if config.get('direct_ppo',{}).get('scenario_worker_pools') or config.get('direct_ppo',{}).get('scenario_worker_buckets'):
                # Short rounds recreate environments. Rotate their first bays
                # using the preserved interaction clock instead of restarting
                # the same few long episodes every round.
                config['direct_ppo']['scenario_round_offset']=(session.config['direct_ppo'].get('scenario_round_offset',0)
                    if session is not None and session.config is not None else cumulative_steps//steps)
            manifest=Path(profiles[profile]['validation'])
            if json.loads(manifest.read_text())['split']!='validation':raise ValueError('Profile decisions require validation split')
            cases=fixed_cases(manifest);round_path=root/f'round_{number:03d}'
            retention_cases=[]
            for retained_manifest in auto.get('retention_manifests',[]):
                if json.loads(Path(retained_manifest).read_text())['split']!='validation':
                    raise ValueError('Retention requires validation split')
                retention_cases.extend(fixed_cases(retained_manifest))
            comparison_cases=[]
            for comparison_manifest in auto.get('comparison_manifests',[]):
                if json.loads(Path(comparison_manifest).read_text())['split']!='validation':
                    raise ValueError('Comparison requires validation split')
                comparison_cases.extend(fixed_cases(comparison_manifest))
            for old_profile in profiles[:profile]:
                old_manifest=Path(old_profile['validation'])
                if json.loads(old_manifest.read_text())['split']!='validation':raise ValueError('Retention requires validation split')
                old_cases=[case for case in fixed_cases(old_manifest) if case['stage']==3]
                limit=auto.get('retention_cases_per_profile',4)
                if auto.get('retention_stratify_styles',False):
                    groups={}
                    for case in old_cases:
                        style=config['layout']['bays'][case['options']['bay_index']].get('parking_style','rviz_rear')
                        groups.setdefault(style,[]).append(case)
                    for group in groups.values():
                        count=min(len(group),max(1,limit//len(groups)))
                        indices=[0] if count==1 else [i*(len(group)-1)//(count-1) for i in range(count)]
                        retention_cases.extend(group[i] for i in indices)
                else:retention_cases.extend(old_cases[:limit])
            # Keep the previous policy as a real baseline for each new difficulty.
            if profile not in best and current is not None and auto.get('validate_baseline',True):
                status('validating_baseline',active_run=None,resume=str(current))
                baseline=assessment(current,config,cases)
                best[profile]=dict(bundle=str(current),metrics=focus_metrics(baseline),validation=baseline)
                write_json(root/f'baseline_profile_{profile}.json',baseline)
                if auto.get('selection_retention_guard',False) and retention_cases:
                    baseline_retained=assessment(current,config,retention_cases)
                    best[profile]['retained']=baseline_retained
                    write_json(root/f'baseline_retention_profile_{profile}.json',baseline_retained)
            status('training',active_run=str(round_path),resume=str(current) if current else None,active_round=number)
            atomic_json(root/'latest_run.json',dict(run=str(round_path),round=number,profile=profile))
            factory={}
            if 'start_bank' in profiles[profile]:
                from .direct_ppo import DirectParkingEnv
                factory['env_factory']=DirectParkingEnv
            if config.get('generalization_training'):
                from .generalization_env import GeneralizationParkingEnv
                factory['env_factory']=GeneralizationParkingEnv
            if session is not None:factory['session']=session
            benchmark=train(config,round_path,steps,str(manifest),current,**factory)
            cumulative_steps=max(cumulative_steps+benchmark['environment_steps'],benchmark.get('final_timesteps',0))
            current=str(round_path/'final')
            if stop.exists() or benchmark.get('stop_reason'):
                status('stopped',active_run=str(round_path),resume=current);return
            kind=evaluation_kind(number,auto)
            # Always finish a bounded experiment with the common full benchmark.
            if max_rounds is not None and number==max_rounds:kind='full'
            if kind!='full':
                diagnostic=None
                if kind=='quick':
                    status('validating_quick',active_run=str(round_path),active_round=number)
                    selected=quick_cases(cases,auto.get('quick_evaluation_cases',40))
                    diagnostic=assessment(current,config,selected)
                    diagnostic.update(evaluation_kind='quick',diagnostic_only=True,used_for_model_selection=False)
                    write_json(round_path/'quick_validation.json',diagnostic)
                history.append(dict(round=number,profile=profile,profile_name=profiles[profile]['name'],
                    steps=benchmark['environment_steps'],validation=None,evaluation_kind=kind,
                    diagnostic_validation=diagnostic,bundle=str(round_path/'final'),
                    wall_seconds=benchmark['wall_seconds'],stale_rounds=stale))
                write_json(root/'history.json',history)
                status('continuing',model=current,active_run=str(round_path),active_round=number,
                    reason='Model saved; full evaluation and policy-selection counters unchanged')
                continue
            status('validating',active_run=str(round_path),active_round=number)
            result=assessment(current,config,cases);write_json(round_path/'auto_validation.json',result)
            retained=assessment(current,config,retention_cases) if retention_cases else None
            if retained is not None:write_json(round_path/'prior_profiles_validation.json',retained)
            comparison_config=copy.deepcopy(config)
            comparison_config['simulation']['horizon']=auto.get('comparison_horizon_seconds',config['simulation']['horizon'])
            compared=assessment(current,comparison_config,comparison_cases) if comparison_cases else None
            if compared is not None:write_json(round_path/'comparison_validation.json',compared)
            from torch.utils.tensorboard import SummaryWriter
            with SummaryWriter(str(round_path/'auto_validation_tb')) as writer:
                for style,values in result.get('styles',{}).items():
                    for key in ('success_rate','clean_success_rate','collision_rate','line_violation_rate'):
                        writer.add_scalar(f'validation_style_{style}/{key}',values[key],number)
                for level,values in result['stages'].items():
                    for key in ('success_rate','mean_position_error','timeout_rate','line_violation_rate',
                                'mean_line_contact_seconds','mean_line_crossings'):
                        if key in values:writer.add_scalar(f'auto_validation_stage_{level}/{key}',values[key],number)
                    for key in ('mean_center_error_m','mean_success_center_error_m'):
                        if values.get(key) is not None:writer.add_scalar(f'auto_validation_stage_{level}/{key}',values[key],number)
            metrics=focus_metrics(result);previous=best.get(profile)
            selection_guard=(not auto.get('selection_retention_guard',False) or
                retention_not_worse(retained,previous.get('retained') if previous else None,
                                    auto.get('selection_retention_drop',0.),auto.get('selection_retention_per_target',False)))
            improved=selection_guard and selection_better(metrics,previous['metrics'] if previous else None,
                                                          auto.get('selection_metric','success_rate'))
            worse=meaningfully_worse(metrics,previous['metrics'] if previous else None,retained,
                                     previous.get('retained') if previous else None,auto)
            bad_rounds=bad_rounds+1 if worse else 0
            if improved:best[profile]=dict(bundle=current,metrics=metrics,validation=result,retained=retained);stale=0
            else:stale+=1
            rollback_limit=int(auto.get('rollback_after_bad_rounds',0));rolled_back=False
            if rollback_limit>0 and bad_rounds>=rollback_limit:
                current=best[profile]['bundle'];rolled_back=True;bad_rounds=0
                write_json(round_path/'rollback.json',dict(resume=current,reason='Persistent measured degradation',
                           timestep_floor=cumulative_steps))
            retention=all(v['success_rate']>=auto['retention_success'] for k,v in result['stages'].items() if int(k)<3)
            if retained is not None:
                if auto.get('retention_relative_to_baseline',False):retention=retention and selection_guard
                else:retention=retention and retained['aggregate']['success_rate']>=auto['retention_success']
            lines_passed=metrics.get('line_violation_rate',0.)<=auto.get('max_line_violation_rate',1.)
            passed=promotion_passed(result,retention,lines_passed,auto,profiles[profile].get('target_ids'))
            streak=streak+1 if passed else 0
            history.append(dict(round=number,profile=profile,profile_name=profiles[profile]['name'],
                                steps=benchmark['environment_steps'],validation=result,evaluation_kind='full',
                                improved=improved,retention_passed=retention,lines_passed=lines_passed,stale_rounds=stale,
                                selection_retention_passed=selection_guard,rolled_back=rolled_back,
                                comparison_metrics=compared['aggregate'] if compared else None,
                                bundle=str(round_path/'final'),wall_seconds=benchmark['wall_seconds']))
            atomic_json(root/'best_by_profile.json',{str(k):v for k,v in best.items()})
            write_json(root/'history.json',history)
            zero_success_rounds=zero_success_rounds+1 if metrics['success_rate']==0 else 0
            steering_limit_rounds=steering_limit_rounds+1 if metrics.get('mean_steering_limit_fraction',0)>.5 else 0
            zero_limit=int(auto.get('zero_success_stop_rounds',0));steering_limit=int(auto.get('steering_limit_stop_rounds',0))
            if (zero_limit and zero_success_rounds>=zero_limit) or (steering_limit and steering_limit_rounds>=steering_limit):
                diagnosis=plateau_diagnosis(result,round_path)
                diagnosis.update(zero_success_rounds=zero_success_rounds,steering_limit_rounds=steering_limit_rounds,
                    steering_limit_fraction=metrics.get('mean_steering_limit_fraction'))
                write_json(root/'diagnosis.json',diagnosis)
                status('needs_review',model=best[profile]['bundle'],reason='Repeated zero-success validation or saturated steering; no difficulty increase')
                return
            if streak>=auto['promotion_checks']:
                if profile==len(profiles)-1:
                    decision='validation_target_met'
                    if auto.get('stop_on_target',True):
                        status('validation_target_met',model=current,acceptance_passed=False,
                               note='Development validation target only; MORAI and full acceptance remain unverified')
                        break
                    write_json(round_path/'validation_target_met.json',dict(model=current,scope='Configured validation only; not universal perfection'))
                    status('continuing',model=current,validation_target_met=True,
                           reason='Validation target reached; continuous learning remains enabled')
                    streak=0
                else:
                    profile+=1;streak=0;stale=0;bad_rounds=0;zero_success_rounds=0;steering_limit_rounds=0
                    status('adjusting_difficulty',model=current,reason='Profile passed with retained earlier performance')
            elif stale>=auto['plateau_rounds']:
                diagnosis=plateau_diagnosis(result,round_path)
                write_json(root/'diagnosis.json',diagnosis)
                write_json(round_path/'diagnosis.json',diagnosis)
                if plateau_action=='report':
                    if resume_strategy=='best':current=best[profile]['bundle']
                    if auto.get('recover_previous_profile',False) and profile>0:
                        profile-=1;streak=0;stale=0
                    status('continuing',model=current,best_model=best[profile]['bundle'],
                           reason='Plateau recorded; continue optimization with diagnosis and configured recovery')
                elif profile>0 and not auto.get('stop_on_plateau',False):
                    profile-=1;current=best[profile]['bundle'];streak=0;stale=0
                    status('adjusting_difficulty',model=current,reason='Plateau: return to prior difficulty')
                else:
                    status('needs_review',model=best[profile]['bundle'],reason='No meaningful validation improvement; diagnosis saved')
                    return
            elif not improved and previous and resume_strategy=='best':
                current=previous['bundle']
                status('continuing',model=current,reason='Preserve the stronger validated policy before the next round')
        else:
            status('budget_complete',model=current,best_model=best.get(profile,{}).get('bundle'),validation_target_met=False,
                   reason='Configured round budget exhausted; success is not assumed')
        # A separate test split is read only after all automatic choices finish.
        held_out=auto.get('held_out')
        if held_out and current:
            if json.loads(Path(held_out).read_text())['split']!='held_out':raise ValueError('Final evaluation requires held_out split')
            status('final_evaluation',model=current,prior_decision=decision)
            final=assessment(current,config,fixed_cases(held_out));write_json(root/'held_out_evaluation.json',final)
            status('finished',model=current,best_model=best.get(profile,{}).get('bundle'),held_out=final,acceptance_passed=False,finish_reason=decision,
                   validation_target_met=decision=='validation_target_met',
                   note='Configured automatic run finished; this is not a parking-success certificate')
    except Exception as error:
        status('failed',error=str(error),resume=current)
        (root/'error.txt').write_text(traceback.format_exc());raise
    finally:
        if session is not None:session.close()
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
