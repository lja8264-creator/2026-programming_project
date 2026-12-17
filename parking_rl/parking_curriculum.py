"""Bounded PPO parking recovery: reset heads, narrow realistic starts, gated expansion."""
import argparse
import copy
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from zoneinfo import ZoneInfo
import numpy as np
import psutil
import shapely
import torch
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from .env import ParkingEnv,load_config
from .direct_ppo import DirectParkingEnv
from .geometry import wrap
from .learning import TimedPPO,load_policy,save_bundle,write_json,fixed_cases,fingerprint
from .near_bay_starts import free_aisle,swept_bodies,sample_bay
from .auto_train import run_auto,apply_profile,atomic_json,promotion_passed

ROOT=Path(__file__).resolve().parents[3]
PROJECT=ROOT/'rear_parking/configs/ppo_parking_curriculum_v6'
STATE=ROOT/'rear_parking/runs/parking_curriculum_training'


def narrow_starts(config,anchor,count,seed,position_jitter,yaw_degrees,allowed):
    rng=np.random.default_rng(seed);rows=[];vehicle=config['vehicle']
    for _ in range(count*100):
        state=copy.deepcopy(anchor['state'])
        state['x']+=float(rng.uniform(-position_jitter,position_jitter))
        state['y']+=float(rng.uniform(-position_jitter,position_jitter))
        state['yaw']=wrap(state['yaw']+float(rng.uniform(-math.radians(yaw_degrees),math.radians(yaw_degrees))))
        body=swept_bodies(np.array([[state['x'],state['y']]]),np.array([state['yaw']]),vehicle)[0]
        if not allowed.covers(shapely.Polygon(body).buffer(.12/math.cos(math.pi/32))):continue
        rows.append(dict(anchor,state=state,start_kind='curriculum_near_bay_past'))
        if len(rows)==count:return rows
    raise ValueError('Not enough realistic narrow starts; do not relax the aisle')


def manifest(path,split,rows,seed):
    write_json(path,dict(split=split,cases=[dict(name=f'{split}_{i:04d}',stage=3,seed=seed+i,options=row)
        for i,row in enumerate(rows)]))


def reset_policy(source,config,output):
    """Reuse hidden features/statistics; reset action/value heads, exploration and optimizer."""
    previous=load_config(Path(source)/'config.yaml');old,old_norm=load_policy(source,previous)
    cfg=config['training'];torch.set_num_threads(cfg['threads'])
    base=DummyVecEnv([lambda:DirectParkingEnv(config)])
    norm=VecNormalize.load(Path(source)/'vecnormalize.pkl',base);norm.training=False;norm.norm_reward=False
    try:
        model=TimedPPO('MlpPolicy',norm,device=cfg['device'],seed=cfg['seed'],
            **{k:cfg[k] for k in ('learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef','target_kl')},
            use_sde=True,sde_sample_freq=8,
            policy_kwargs=dict(net_arch=cfg['net_arch'],activation_fn=old.policy.activation_fn,squash_output=True,log_std_init=-3.),verbose=0)
        incoming=old.policy.state_dict();outgoing=model.policy.state_dict();copied=[]
        for key,value in incoming.items():
            if key.startswith('mlp_extractor.') and key in outgoing and outgoing[key].shape==value.shape:
                outgoing[key]=value.clone();copied.append(key)
        model.policy.load_state_dict(outgoing)
        with torch.no_grad():
            torch.nn.init.orthogonal_(model.policy.action_net.weight,gain=.01)
            model.policy.action_net.bias.zero_()
            model.policy.value_net.weight.zero_();model.policy.value_net.bias.zero_()
            observations=np.array([base.envs[0].reset(options=row)[0] for row in config['direct_ppo']['training_starts'][:64]])
            tensor=torch.as_tensor(norm.normalize_obs(observations),device=model.device)
            features=model.policy.extract_features(tensor)
            latent=model.policy.mlp_extractor.forward_actor(features)
            rms=float(torch.sqrt((latent**2).sum(1).mean()).item())
            for i,target in enumerate((.35,.45)):model.policy.log_std[:,i].fill_(math.log(target/max(rms,1e-3)))
        model.num_timesteps=old.num_timesteps
        # Audit stochastic actions with refreshed gSDE noise, not predict()'s cached noise.
        samples=[]
        with torch.no_grad():
            deterministic=model.policy.get_distribution(tensor).get_actions(deterministic=True).cpu().numpy()
            old_actions=old.predict(old_norm.normalize_obs(observations.copy()),deterministic=True)[0]
            for _ in range(64):
                model.policy.reset_noise(len(tensor))
                samples.append(model.policy.get_distribution(tensor).get_actions(deterministic=False).cpu().numpy())
        sampled=np.concatenate(samples)
        report=dict(source=str(Path(source).resolve()),copied_hidden_parameters=copied,
            reset_parameters=['action_net.weight','action_net.bias','value_net.weight','value_net.bias','log_std','optimizer'],
            observation_statistics='copied and frozen',distribution='gSDE with tanh-bounded actions; noise renewed every 8 decisions',
            target_latent_action_std=[.35,.45],sampled_action_std=sampled.std(0).tolist(),
            old_deterministic_steering_limit_fraction=float((np.abs(old_actions[:,0])>=.95).mean()),
            new_deterministic_steering_limit_fraction=float((np.abs(deterministic[:,0])>=.95).mean()),
            new_stochastic_steering_limit_fraction=float((np.abs(sampled[:,0])>=.95).mean()),
            max_abs_initial_deterministic_action=float(np.abs(deterministic).max()),
            action_speed_scale='normalized action times current physical speed cap',source_timesteps=old.num_timesteps,
            initial_success_not_assumed=True,commands_sent=False)
        if report['new_stochastic_steering_limit_fraction']>.1:raise ValueError('Initial policy still saturates; do not launch')
        save_bundle(model,config,output,norm);write_json(Path(output)/'reset_audit.json',report)
        return report
    finally:
        if old_norm is not None:old_norm.close()
        norm.close()


def build():
    if PROJECT.exists():
        if (PROJECT/'curriculum.json').exists() and (PROJECT/'warm_start/metadata.json').exists():return PROJECT/'config.yaml'
        raise RuntimeError(f'Curriculum build is incomplete; preserve and inspect {PROJECT}')
    from .train_launcher import checkpoint
    original=load_config(ROOT/'rear_parking/configs/ppo_near_bay_v5/config.yaml')
    source=checkpoint(original);c=copy.deepcopy(original)
    c['simulation']['action_speed_scale']='command_cap'
    c['training'].update(seed=20261110,learning_rate=1e-4,ent_coef=.005,target_kl=.015,
        use_sde=True,sde_sample_freq=8,policy_kwargs=dict(squash_output=True,log_std_init=-3.),
        freeze_obs_normalization=True,curriculum=False,stop_file=str(PROJECT/'STOP'))
    c['training'].pop('resume_timestep_floor',None)
    allowed=free_aisle(c);shapely.prepare(allowed)
    first='angled_01';first_index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==first)
    lane=c['handoff_starts']['lanes'][first];axis=np.array(lane['axis']);side=np.array(lane['side']);portal=np.array(lane['portal'])
    offset=(c['vehicle']['front']-c['vehicle']['rear'])/2
    candidates=[row for row in original['direct_ppo']['training_starts'] if row['bay_index']==first_index and row['start_kind']=='near_bay_past']
    def anchor_cost(row):
        state=row['state'];center=np.array([state['x'],state['y']])+offset*np.array([math.cos(state['yaw']),math.sin(state['yaw'])])
        return ((center-portal)@axis-2.5)**2+((center-portal)@side-2.8)**2
    anchor=copy.deepcopy(min(candidates,key=anchor_cost));anchor['state']['yaw']=lane['yaw']
    PROJECT.mkdir(parents=True)
    profiles=[];all_train=[];all_valid=[];all_held=[];env=ParkingEnv(c)
    stages=[('one_bay_narrow',[first],.10,2.),('one_bay_wider',[first],.40,4.),
        ('one_bay_full',[first],None,None),('three_bays',['angled_01','angled_02','angled_03'],None,None),
        ('eleven_bays',[b['id'] for b in c['layout']['bays'] if b['id'].startswith('angled_')],None,None),
        ('all_twenty_one',original['direct_ppo']['target_ids'],None,None)]
    try:
        for number,(name,ids,jitter,yaw_range) in enumerate(stages):
            folder=PROJECT/name;folder.mkdir()
            def wide(count,seed):
                rows=[]
                for k,key in enumerate(ids):
                    index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==key)
                    n=count//len(ids)+(k<count%len(ids));per_bucket=math.ceil(n/3)
                    sampled,_,_=sample_bay(c,c['layout']['bays'][index],index,seed+k,per_bucket,allowed,env)
                    ordered=[sampled[g*per_bucket+i] for i in range(per_bucket) for g in range(3)]
                    rows.extend(ordered[:n])
                return rows
            validation_count=max(100,10*len(ids))
            if jitter is not None:
                train_rows=narrow_starts(c,anchor,64 if number==0 else 128,121000000+number,jitter,yaw_range,allowed)
                valid=narrow_starts(c,anchor,100,122000000+number,jitter,yaw_range,allowed)
                held=narrow_starts(c,anchor,100,123000000+number,jitter,yaw_range,allowed)
            else:
                train_rows=[copy.deepcopy(row) for row in original['direct_ppo']['training_starts'] if c['layout']['bays'][row['bay_index']]['id'] in ids]
                valid=wide(validation_count,124000000+number*1000);held=wide(validation_count,125000000+number*1000)
            for row in train_rows+valid+held:env.reset(options=row)
            write_json(folder/'starts.json',dict(starts=train_rows))
            manifest(folder/'validation.json','validation',valid,126000000+number*1000)
            manifest(folder/'held_out.json','held_out',held,127000000+number*1000)
            profiles.append(dict(name=name,target_ids=ids,start_bank=str(folder/'starts.json'),
                validation=str(folder/'validation.json'),held_out=str(folder/'held_out.json'),
                simulation=dict(horizon=180.)))
            all_train.extend(train_rows);all_valid.extend(valid);all_held.extend(held)
            print(f'Built {name}: targets={len(ids)}, train={len(train_rows)}, validation={len(valid)}',flush=True)
    finally:env.close()
    signatures=lambda rows:{json.dumps(row['state'],sort_keys=True) for row in rows}
    if signatures(all_train)&(signatures(all_valid)|signatures(all_held)) or signatures(all_valid)&signatures(all_held):
        raise ValueError('Curriculum train/validation/held-out overlap')
    apply_profile(c,profiles[0])
    c['auto_training']=dict(profiles=profiles,steps_per_round=4096,max_rounds=32,
        promotion_success=.8,promotion_target_success=.8,promotion_checks=2,retention_success=.8,
        retention_cases_per_profile=20,plateau_rounds=3,plateau_action='stop',stop_on_plateau=True,
        zero_success_stop_rounds=3,steering_limit_stop_rounds=2,selection_metric='clean_success_rate',
        resume_strategy='best',validate_baseline=False,stop_on_target=True,
        max_line_violation_rate=.2,selection_retention_guard=True,selection_retention_drop=.0,
        method_start_timesteps=json.loads((source/'metadata.json').read_text())['timesteps'])
    continuous_settings(c)
    config_path=PROJECT/'config.yaml';config_path.write_text(yaml.safe_dump(c,sort_keys=False))
    audit=reset_policy(source,c,PROJECT/'warm_start')
    write_json(PROJECT/'curriculum.json',dict(profiles=profiles,initialization=audit,source=str(source),
        promotion='At least 80% success on separate >=100 cases, every target >=80%, two consecutive checks; retain prior profiles',
        stop='Manual STOP; zero success, steering limits and plateaus are diagnostics only; no default round budget',
        test_split_reserved=True,live_deployment_changed=False))
    return config_path


def alive(job):
    try:
        process=psutil.Process(job['pid'])
        return process.is_running() and process.status()!=psutil.STATUS_ZOMBIE and abs(process.create_time()-job['created_at'])<.01
    except (psutil.NoSuchProcess,psutil.AccessDenied,KeyError):return False


def continuous_settings(config):
    """Keep accumulating updates until the user stops; validation only gates difficulty."""
    config['auto_training'].update(max_rounds=None,stop_on_target=False,resume_strategy='latest',
        plateau_action='report',stop_on_plateau=False,zero_success_stop_rounds=0,
        steering_limit_stop_rounds=0,rollback_after_bad_rounds=0,recover_previous_profile=False)
    if config['auto_training'].get('protect_validated_policy',False):
        accumulate=config['auto_training'].get('accumulate_updates',False)
        config['auto_training'].update(resume_strategy='latest'if accumulate else'best',validate_baseline=True,
            rollback_after_bad_rounds=3 if accumulate else 1,rollback_success_drop=0.,rollback_retention_drop=0.)
    return config


def guarded_resume(config,latest):
    """Keep the interaction clock, but restart from measured best weights."""
    auto=config['auto_training']
    if not auto.get('protect_validated_policy',False):return Path(latest)
    entry=auto.get('resume_best',{}).get(str(auto.get('start_profile',0)))
    selected=Path(entry['bundle']) if entry else Path(latest)
    if fingerprint(load_config(selected/'config.yaml'))!=fingerprint(config):
        raise ValueError('Protected resume observation/action contract differs')
    config['training']['resume_timestep_floor']=max(
        int(config['training'].get('resume_timestep_floor',0)),
        int(json.loads((Path(latest)/'metadata.json').read_text())['timesteps']),
        int(json.loads((selected/'metadata.json').read_text())['timesteps']))
    return selected


def explicit_resume(config,bundle):
    bundle=Path(bundle).resolve();metadata=json.loads((bundle/'metadata.json').read_text())
    if (metadata['preprocessing']!=fingerprint(config)
            or fingerprint(load_config(bundle/'config.yaml'))!=fingerprint(config)):
        raise ValueError('Explicit resume observation/action contract differs')
    if hashlib.sha256((bundle/'model.zip').read_bytes()).hexdigest()!=metadata['model_sha256']:
        raise ValueError('Explicit resume checkpoint hash mismatch')
    if metadata['normalization']and not(bundle/'vecnormalize.pkl').exists():
        raise ValueError('Explicit resume normalization is missing')
    config['training']['resume_timestep_floor']=max(int(config['training'].get('resume_timestep_floor',0)),metadata['timesteps'])
    config['auto_training'].update(resume_best={},resume_stale_rounds=0,resume_promotion_streak=0)
    return bundle


def mixed_case_settings(config,reset_progress=True):
    """Use the existing surveyed all-bay starts and validation as one mixed task."""
    profiles=config['auto_training']['profiles']
    selected=copy.deepcopy(max(profiles,key=lambda p:len(p['target_ids'])))
    selected['name']='mixed_21_bays_3_positions'+('_recovery_v7' if config.get('recovery') else '')
    config['auto_training'].update(profiles=[selected],start_profile=0,steps_per_round=32768,case_mode='mixed')
    if reset_progress:
        config['auto_training'].update(resume_promotion_streak=0,resume_zero_success_rounds=0,
            resume_steering_limit_rounds=0,resume_stale_rounds=0,resume_best={})
    config['direct_ppo']['balanced_scenarios']=True
    config['direct_ppo']['scope']='Shared PPO: all selected bays and before/alongside/past handoff poses, balanced across workers'
    apply_profile(config,selected)
    return config


def curriculum_case_settings(config,reset_progress=True):
    auto=config['auto_training']
    profiles=auto['profiles']if auto.get('custom_curriculum',False)else load_config(build())['auto_training']['profiles']
    auto.update(case_mode='curriculum',steps_per_round=4096,profiles=profiles)
    if reset_progress:
        auto.update(start_profile=0,resume_promotion_streak=0,resume_zero_success_rounds=0,
            resume_steering_limit_rounds=0,resume_stale_rounds=0,resume_best={})
    return config


def latest_saved_bundle(controller,fallback):
    candidates=[]
    controller=Path(controller)
    for run in controller.glob('round_*'):
        for path in [run/'initial',run/'final',*run.glob('checkpoint_*')]:
            try:
                metadata=json.loads((path/'metadata.json').read_text())
                if not (path/'model.zip').exists():continue
                if metadata['normalization'] and not (path/'vecnormalize.pkl').exists():continue
                candidates.append((int(metadata['timesteps']),path.name=='final',path))
            except (OSError,ValueError,KeyError):continue
    return max(candidates,key=lambda item:item[:2])[2] if candidates else Path(fallback)


def inhibit_sleep(command):
    executable=shutil.which('systemd-inhibit')
    if not executable:return command,False
    prefix=[executable,'--what=idle:sleep','--mode=block','--who=Parking PPO training',
        '--why=Keep overnight training running']
    try:
        probe=subprocess.run(prefix+['/usr/bin/true'],capture_output=True,timeout=5)
        if probe.returncode==0:return prefix+command,True
    except (OSError,subprocess.TimeoutExpired):pass
    return command,False


def speed_training_project(config_path):
    config_path=Path(config_path).resolve();config=load_config(config_path)
    source=Path(config['speed_profile_training']['warm_start']).resolve()
    if fingerprint(load_config(source/'config.yaml'))!=fingerprint(config):
        raise ValueError('Speed training project differs from its explicit warm start')
    return dict(config=str(config_path),initial_bundle=str(source))


def launch(args):
    STATE.mkdir(parents=True,exist_ok=True)
    project_file=STATE/'training_project.json'
    project=json.loads(project_file.read_text()) if project_file.exists() else None
    explicit_config=getattr(args,'config',None)
    if project and project.get('module')=='parking_rl.fresh_multimap_training'and not explicit_config and not getattr(args,'resume_bundle',None):
        from .fresh_multimap_training import launch as launch_fresh
        launch_fresh(Path(project['config']).parent)
        return
    config_path=build()
    if explicit_config:project=speed_training_project(explicit_config)
    if project:config_path=Path(project['config'])
    with (STATE/'launcher.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        job_path=STATE/'job.json';job=json.loads(job_path.read_text()) if job_path.exists() else None
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        if (explicit_config or getattr(args,'resume_bundle',None)) and job and alive(job):
            raise RuntimeError('Save and stop the current training before switching its speed project')
        if job and alive(job):controller=Path(job['controller']);print(f'Curriculum already running: {controller}',flush=True)
        else:
            c=continuous_settings(load_config(config_path));resume=Path(project['initial_bundle']) if project else PROJECT/'warm_start';previous_case_mode='curriculum'
            c['training'].update(num_envs=args.envs,evaluation_workers=args.eval_workers,
                n_steps=c['training'].get('total_rollout_steps',512)//args.envs)
            compatible=job and fingerprint(load_config(Path(job['controller'])/'launch_config.yaml'))==fingerprint(c)
            if job and not compatible:
                saved=latest_saved_bundle(job['controller'],resume)
                c['training']['resume_timestep_floor']=max(json.loads((saved/'metadata.json').read_text())['timesteps'],
                    json.loads((resume/'metadata.json').read_text())['timesteps'])
            if compatible:
                previous=Path(job['controller']);status=json.loads((previous/'auto_status.json').read_text())
                previous_case_mode=load_config(previous/'launch_config.yaml')['auto_training'].get('case_mode','curriculum')
                c['auto_training']['start_profile']=status['profile']
                history=[]
                for item in reversed(status.get('history',[])):
                    if item['profile']!=status['profile']:break
                    if item.get('validation') is None:continue
                    history.append(item)
                def trailing(predicate):
                    n=0
                    for item in history:
                        if not predicate(item):break
                        n+=1
                    return n
                a=c['auto_training'];targets=a['profiles'][status['profile']]['target_ids']
                a['resume_promotion_streak']=trailing(lambda item:promotion_passed(item['validation'],item['retention_passed'],item['lines_passed'],a,targets))
                a['resume_zero_success_rounds']=trailing(lambda item:item['validation']['aggregate']['success_rate']==0)
                a['resume_steering_limit_rounds']=trailing(lambda item:item['validation']['aggregate'].get('mean_steering_limit_fraction',0)>.5)
                a['resume_stale_rounds']=history[0].get('stale_rounds',0) if history else 0
                for key,field in [('resume_promotion_streak','promotion_streak'),('resume_zero_success_rounds','zero_success_rounds'),
                                  ('resume_steering_limit_rounds','steering_limit_rounds'),('resume_stale_rounds','stale_rounds')]:
                    if field in status:a[key]=status[field]
                best_file=previous/'best_by_profile.json'
                if best_file.exists():a['resume_best']=json.loads(best_file.read_text())
                candidate=status.get('best_model') or status.get('model') or status.get('resume')
                if status.get('active_run') and status['phase'] in ('training','validating','stopped','failed'):
                    run=Path(status['active_run']);bundles=[]
                    for path in [run/'initial',run/'final',*run.glob('checkpoint_*')]:
                        if (path/'metadata.json').exists():bundles.append((json.loads((path/'metadata.json').read_text())['timesteps'],path))
                    if bundles:candidate=str(max(bundles,key=lambda item:item[0])[1])
                if candidate and (Path(candidate)/'metadata.json').exists():resume=Path(candidate)
                resume=latest_saved_bundle(previous,resume)
                c['training']['resume_timestep_floor']=max(int(c['training'].get('resume_timestep_floor',0)),
                    json.loads((resume/'metadata.json').read_text())['timesteps'],
                    c['auto_training']['method_start_timesteps']+status.get('method_environment_steps',0))
            case_mode=getattr(args,'case_mode',None)or ('curriculum'if c['auto_training'].get('custom_curriculum',False)else 'mixed')
            if case_mode=='mixed':
                mixed_case_settings(c,reset_progress=previous_case_mode!='mixed')
            else:
                curriculum_case_settings(c,reset_progress=previous_case_mode!='curriculum')
            if getattr(args,'resume_bundle',None):resume=explicit_resume(c,args.resume_bundle)
            resume=guarded_resume(c,resume)
            stamp=datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S')
            controller=Path(tempfile.mkdtemp(prefix=f'parking_curriculum_{stamp}_',dir=STATE.parent))
            c['auto_training']['max_rounds']=args.rounds
            if args.steps is not None:c['auto_training']['max_rounds']=max(1,math.ceil(args.steps/c['auto_training']['steps_per_round']))
            runtime=controller/'launch_config.yaml';runtime.write_text(yaml.safe_dump(c,sort_keys=False))
            if explicit_config:atomic_json(project_file,project)
            command=[sys.executable,'-m','parking_rl.parking_curriculum','run','--config',str(runtime),'--output',str(controller),'--resume',str(resume)]
            command,sleep_inhibited=inhibit_sleep(command)
            log_path=controller/'controller.log'
            with log_path.open('w') as log:
                process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            job=dict(pid=process.pid,created_at=psutil.Process(process.pid).create_time(),controller=str(controller),
                command=command,sleep_inhibited=sleep_inhibited)
            atomic_json(job_path,job)
            print(f'Curriculum PID: {process.pid}\nController: {controller}\nLog: {log_path}',flush=True)
        atomic_json(STATE/'latest_controller.json',dict(controller=str(controller)))
        if not args.no_view:
            view_job=STATE/'viewer_job.json'
            old=json.loads(view_job.read_text()) if view_job.exists() else None
            runtime_config=load_config(controller/'launch_config.yaml')
            viewer_module='parking_rl.live_grid' if runtime_config['training'].get('num_envs',1)>1 else 'parking_rl.live_view'
            if old and alive(old) and old.get('controller')==str(controller) and old.get('viewer_module')==viewer_module:return
            ready=STATE/'viewer_ready.json';ready.unlink(missing_ok=True)
            command=[sys.executable,'-m',viewer_module,'--run',str(controller),'--ready-file',str(ready)]
            if viewer_module=='parking_rl.live_grid':command+=['--screenshot-file',str(STATE/'viewer.png')]
            with (STATE/'viewer.log').open('w') as log:
                process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+20
            while not ready.exists() and process.poll() is None and time.monotonic()<deadline:time.sleep(.1)
            if process.poll() is not None:raise RuntimeError(f'Viewer exited; training is separate. See {STATE/"viewer.log"}')
            atomic_json(view_job,dict(pid=process.pid,created_at=psutil.Process(process.pid).create_time(),
                controller=str(controller),viewer_module=viewer_module))
            if ready.exists() and old and alive(old):
                previous_view=psutil.Process(old['pid'])
                if any(name in previous_view.cmdline() for name in ('parking_rl.live_view','parking_rl.live_grid')):previous_view.terminate()
            print(f"Opened {runtime_config['training']['num_envs']}-environment grid." if viewer_module=='parking_rl.live_grid' else 'Opened training view.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('build')
    sub.add_parser('stop')
    sub.add_parser('status')
    p=sub.add_parser('launch');p.add_argument('--no-view',action='store_true');p.add_argument('--rounds',type=int);p.add_argument('--steps',type=int)
    p.add_argument('--envs',type=int,default=8);p.add_argument('--eval-workers',type=int,default=8)
    p.add_argument('--case-mode',choices=['mixed','curriculum'],help='Default follows a custom curriculum, otherwise mixed')
    p.add_argument('--config',help='Explicit prepared speed-training project; current job must be saved/stopped first')
    p.add_argument('--resume-bundle',help='Explicit compatible candidate checkpoint, with a fresh validation baseline')
    p=sub.add_parser('run');p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--resume',required=True)
    args=parser.parse_args()
    if args.mode=='build':print(build())
    elif args.mode=='run':run_auto(args.config,args.output,args.resume)
    elif args.mode in ('stop','status'):
        job_path=STATE/'job.json'
        if not job_path.exists():print('No curriculum has been launched.');return
        job=json.loads(job_path.read_text());controller=Path(job['controller'])
        if args.mode=='stop':
            (controller/'STOP').touch();print(f'Requested normal save-and-stop: {controller}')
        else:
            status_path=controller/'auto_status.json'
            if status_path.exists():
                status=json.loads(status_path.read_text());progress=controller/'evaluation_progress.json'
                if status['phase'].startswith('validating') and progress.exists():status['evaluation_progress']=json.loads(progress.read_text())
                print(json.dumps(status,indent=2))
            else:print(json.dumps(job,indent=2))
    else:
        if (args.rounds is not None and args.rounds<=0) or (args.steps is not None and args.steps<=0):parser.error('Training budget must be positive')
        if args.envs<1 or args.envs>16 or 512%args.envs or args.eval_workers<1:
            parser.error('Use 1, 2, 4, 8, or 16 training environments and positive evaluation workers')
        launch(args)


if __name__=='__main__':main()
