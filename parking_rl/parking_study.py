"""Preserved reference -> PPO control -> verified BC/DAgger -> matched PPO.

All preparation and training are offline. A qualified candidate is exported for
the separate MORAI preview/commissioning interface, never driven by this module.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import yaml
from .env import load_config
from .learning import fingerprint,write_json
from .auto_train import atomic_json,focus_metrics
from .study_sampling import prepare_starts,pose_key

ROOT=Path(__file__).resolve().parents[3]


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(parent,source,output,rounds=10):
    parent=Path(parent).resolve();source=Path(source).resolve();root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve previous studies: choose a new output')
    c=load_config(parent/'config.yaml');old=load_config(source/'config.yaml')
    if fingerprint(c)!=fingerprint(old):raise ValueError('Policy contract differs')
    meta=json.loads((source/'metadata.json').read_text())
    if digest(source/'model.zip')!=meta['model_sha256']:raise ValueError('Source checkpoint changed')
    if rounds<1:raise ValueError('Positive pilot round budget required')
    root.mkdir(parents=True);ref=root/'reference';ref.mkdir()
    shutil.copytree(source,ref/'model')
    for name in ('auto_validation.json','prior_profiles_validation.json','benchmark.json'):
        if not (source.parent/name).exists():raise ValueError('Source requires completed common evaluation: '+name)
        shutil.copy2(source.parent/name,ref/name)
    for name in ('validation.json','held_out.json','ordinary_retention.json'):
        shutil.copy2(parent/name,root/name)
    reserved=set()
    for name in ('validation.json','held_out.json','ordinary_retention.json'):
        reserved.update(pose_key(row['options']) for row in json.loads((root/name).read_text())['cases'])
    c['auto_training']['profiles'][0].update(validation=str(root/'validation.json'),held_out=str(root/'held_out.json'))
    profiles=prepare_starts(c,root/'sampling',reserved)
    c['auto_training'].update(profiles=profiles,max_rounds=rounds,steps_per_round=4096,
        full_evaluation_every=10,quick_evaluation_every=2,quick_evaluation_cases=40,
        retention_manifests=[str(root/'ordinary_retention.json')],comparison_manifests=[],
        start_profile=0,resume_promotion_streak=0,resume_stale_rounds=0,
        resume_zero_success_rounds=0,resume_steering_limit_rounds=0)
    # This is explicitly PPO continuation of an imitation-initialized model.
    # Both experiment arms have no imitation-gradient anchor during PPO.
    c['training']['demonstration_anchor']=None
    c['training'].update(num_envs=8,n_steps=256,total_rollout_steps=2048,evaluation_workers=2,
        freeze_obs_normalization=True,checkpoint_every=2048,seed=20261116)
    c['training'].pop('resume_timestep_floor',None)
    c['speed_profile_training']=dict(warm_start=str(ref/'model'))
    c['training']['stop_file']=str(root/'STOP')
    c['direct_ppo']['training_starts']=json.loads((root/'sampling/starts.json').read_text())['starts']
    c['generalization_training']=copy.deepcopy(profiles[0]['generalization_training'])
    baseline=json.loads((ref/'auto_validation.json').read_text());retained=json.loads((ref/'prior_profiles_validation.json').read_text())
    c['auto_training']['resume_best']={'0':dict(bundle=str(ref/'model'),metrics=focus_metrics(baseline),validation=baseline,retained=retained)}
    # Only training reset sampling changes; fixed explicit evaluation dynamics
    # and manifests remain exactly those of the saved reference evaluation.
    for key in ('layout','vehicle','reward','simulation','boundary_clearance_training','unproductive_stop_training'):
        if c.get(key)!=old.get(key):raise ValueError('Unplanned evaluation/physical change: '+key)
    if fingerprint(c)!=fingerprint(old):raise ValueError('Input/action contract changed')
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    provenance=dict(source=str(source),source_controller=str(source.parent.parent),source_timesteps=meta['timesteps'],
        source_files={p.name:digest(p) for p in source.iterdir() if p.is_file()},
        original_results_preserved=True,reference_model_sha256=meta['model_sha256'],
        evaluation_manifests={name:digest(root/name) for name in ('validation.json','held_out.json','ordinary_retention.json')},
        planned_ppo_steps_per_arm=rounds*4096,seeds=[20261116],pilot_single_seed=True,
        ppo_anchor_disabled=True,prior_model_may_contain_imitation_learning=True,
        stages=['preserved_reference','sampling_curriculum','ppo_control','hybrid_astar_execution_audit',
            'bc','dagger','matched_ppo','common_evaluation','morai_preview_gate'],
        morai_vehicle_commands_sent=False,default_deployment_changed=False)
    write_json(root/'provenance.json',provenance);return root


def reserved_starts(root):
    return {pose_key(r['options']) for name in ('validation.json','held_out.json','ordinary_retention.json')
        for r in json.loads((Path(root)/name).read_text())['cases']}


def run_arm(root,name,config,source):
    root=Path(root);folder=root/name;path=root/(name+'_config.yaml')
    c=copy.deepcopy(config);c['training']['stop_file']=str(folder/'STOP')
    if name!='ppo_control':
        # BC/DAgger changes the actor: evaluate its starting policy once before
        # selection. Never reuse a pre-BC baseline as the same checkpoint.
        c['auto_training']['resume_best']={}
    path.write_text(yaml.safe_dump(c,sort_keys=False))
    command=[sys.executable,'-m','parking_rl.parking_curriculum','run','--config',str(path),
        '--output',str(folder),'--resume',str(source)]
    log=root/(name+'.log')
    with log.open('w') as stream:
        process=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    while process.poll() is None:
        if (root/'STOP').exists() and folder.exists():(folder/'STOP').touch()
        try:
            state=json.loads((folder/'auto_status.json').read_text())
            state.update(pid=os.getpid(),experiment_stage=name,profile_name=name+' / '+state.get('profile_name',''))
            atomic_json(root/'auto_status.json',state)
            active=state.get('active_run')
            if active:atomic_json(root/'latest_run.json',dict(run=active))
            progress=folder/'evaluation_progress.json'
            if progress.exists():atomic_json(root/'evaluation_progress.json',json.loads(progress.read_text()))
        except (FileNotFoundError,json.JSONDecodeError):pass
        time.sleep(.5)
    if process.returncode:raise RuntimeError(name+' learner failed: '+log.read_text()[-1600:])
    if (root/'STOP').exists():raise InterruptedError('Study stopped after preserving active checkpoint')
    state=json.loads((folder/'auto_status.json').read_text())
    runs=sorted(folder.glob('round_*/auto_validation.json'))
    if not runs:raise RuntimeError('No full common evaluation completed for '+name)
    final=runs[-1].parent/'final'
    if state['phase'] not in ('budget_complete','finished','validation_target_met'):
        raise RuntimeError('Experiment ended before its fixed budget: '+state['phase'])
    return final


def run(root):
    root=Path(root).resolve();config=load_config(root/'config.yaml');reserved=reserved_starts(root)
    journal=dict(stage='ppo_control',started_at=time.time(),stages=[],vehicle_commands_sent=False)
    def phase(name,**extra):
        journal.update(stage=name,updated_at=time.time(),**extra);atomic_json(root/'study_status.json',journal)
        atomic_json(root/'auto_status.json',dict(phase='validating_expert' if name=='expert_collection' else name,
            pid=os.getpid(),profile_name=name,round=0,updated_at=str(time.time())))
    try:
        phase('ppo_control')
        control=run_arm(root,'ppo_control',config,root/'reference/model')
        journal['stages'].append(dict(name='ppo_control',bundle=str(control)))
        phase('expert_collection')
        from .hybrid_expert import collect,dagger
        expert=collect(config,root/'expert',reserved,per_target=2,timeout=4.,stop=root/'STOP')
        journal['stages'].append(dict(name='expert_collection',report=expert['splits'],
            covered_targets=expert['covered_targets'],missing_targets=expert['missing_targets']))
        if len(expert['covered_targets'])<3:raise RuntimeError('Insufficient expert coverage; do not fit a one-bay shortcut')
        phase('bc_training')
        from .study_imitation import fit
        fit(config,root/'reference/model',root/'expert',root/'bc')
        phase('dagger_collection')
        corrections=dagger(config,root/'bc/model',root/'expert',root/'dagger',reserved,limit=16,
            timeout=4.,stop=root/'STOP')
        journal['stages'].append(dict(name='dagger_collection',accepted_new_recoveries=corrections['accepted_new_recoveries'],
            learner_environment_steps=corrections['student_environment_steps']))
        if corrections['accepted_new_recoveries']<1:raise RuntimeError('No expert-verified DAgger corrections; preserve BC and diagnose')
        phase('dagger_bc_training')
        fit(config,root/'bc/model',root/'dagger',root/'dagger_bc')
        phase('imitation_ppo')
        candidate=run_arm(root,'imitation_ppo',config,root/'dagger_bc/model')
        journal['stages'].append(dict(name='imitation_ppo',bundle=str(candidate)))
        phase('common_comparison')
        before=json.loads((root/'reference/auto_validation.json').read_text())
        a=json.loads((control.parent/'auto_validation.json').read_text());b=json.loads((candidate.parent/'auto_validation.json').read_text())
        comparisons={name:dict(aggregate=r['aggregate'],task_groups=r['task_groups'],targets=r['targets'])
            for name,r in [('reference',before),('ppo_control',a),('bc_dagger_ppo',b)]}
        # Untouched held-out starts are consumed only after fitting/selection.
        from .parallel_evaluation import evaluate_bundle
        held=json.loads((root/'held_out.json').read_text())['cases']
        for name,bundle in [('ppo_control',control),('bc_dagger_ppo',candidate)]:
            report=evaluate_bundle(bundle,config,held,workers=2,deterministic=True,
                env_factory=__import__('parking_rl.generalization_env',fromlist=['GeneralizationParkingEnv']).GeneralizationParkingEnv,
                progress_file=root/'evaluation_progress.json')
            write_json(root/(name+'_held_out.json'),report)
            comparisons[name]['held_out']=dict(aggregate=report['aggregate'],task_groups=report['task_groups'])
        qualified=all(v['success_rate']>=.8 for v in b['task_groups'].values()) and b['aggregate']['collision_rate']==0
        qualified=qualified and all(v['success_rate']>=.8 for v in comparisons['bc_dagger_ppo']['held_out']['task_groups'].values())
        write_json(root/'comparison.json',dict(results=comparisons,same_ppo_budget=True,
            ppo_steps_per_arm=config['auto_training']['max_rounds']*4096,
            expert_compute_separate=True,prior_imitation_initialization_shared=True,pilot_single_seed=True,
            repeated_seed_validation_required=True,morai_gate_passed=qualified,vehicle_commands_sent=False))
        phase('needs_review',candidate=str(candidate),morai_gate_passed=qualified,
            reason='Offline pilot complete; repeated-seed and MORAI validation pending' if qualified else
                'Offline acceptance not met; no automatic MORAI driving or deployment')
    except InterruptedError as error:phase('stopped',reason=str(error))
    except Exception as error:
        phase('failed',error=str(error));(root/'study_error.txt').write_text(traceback.format_exc());raise


def launch(root):
    import fcntl
    import psutil
    from .parking_curriculum import STATE,alive,inhibit_sleep
    root=Path(root).resolve();STATE.mkdir(parents=True,exist_ok=True)
    with (STATE/'launcher.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        old=json.loads((STATE/'job.json').read_text())
        if alive(old):raise RuntimeError('Preserve and stop the existing learner before launching study')
        if (root/'activation.json').exists():raise ValueError('Study already activated')
        backup=root/'before_activation';backup.mkdir()
        for name in ('job.json','viewer_job.json','latest_controller.json','training_project.json'):
            if (STATE/name).exists():shutil.copy2(STATE/name,backup/name)
        command,inhibited=inhibit_sleep([sys.executable,'-m','parking_rl.parking_study','run','--root',str(root)])
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (root/'study.log').open('w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        psutil.Process(process.pid).nice(10)
        job=dict(pid=process.pid,created_at=psutil.Process(process.pid).create_time(),controller=str(root),
            command=command,sleep_inhibited=inhibited,scope='Offline controlled PPO/BC/DAgger study; no MORAI commands')
        atomic_json(STATE/'job.json',job);atomic_json(root/'activation.json',job)
        atomic_json(STATE/'latest_controller.json',dict(controller=str(root)))
        atomic_json(STATE/'training_project.json',dict(config=str(root/'config.yaml'),initial_bundle=str(root/'reference/model')))
        print(json.dumps(job,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--parent',required=True);p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--rounds',type=int,default=10)
    for name in ('run','launch'):
        p=sub.add_parser(name);p.add_argument('--root',required=True)
    a=parser.parse_args()
    if a.command=='prepare':print(prepare(a.parent,a.source,a.output,a.rounds))
    elif a.command=='run':run(a.root)
    else:launch(a.root)


if __name__=='__main__':main()
