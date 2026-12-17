"""SB3 PPO training, immutable evaluation manifests, checkpoint bundles."""
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
from contextlib import contextmanager
import time
import numpy as np
import psutil
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize,SubprocVecEnv,VecMonitor
from .env import ParkingEnv
from .providers import observation_contract
from .action_codec import encoding,decode,encode


def write_json(path, value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def fingerprint(config):
    schema,names=observation_contract(config)
    result=dict(schema=schema,names=names,max_speed=config['vehicle']['max_speed'],
                max_steer=config['vehicle']['max_steer'],rays=16)
    if config.get('observation',{}).get('paint_rays',False) or config.get('observation',{}).get('control_history',False):result['decision_dt']=config['simulation']['dt']
    if config.get('observation',{}).get('control_history',False):result['history_stop_speed']=config['vehicle']['gear_stop_speed']
    if 'speed_deadband_mps' in config['vehicle']:result['speed_deadband_mps']=config['vehicle']['speed_deadband_mps']
    if 'command_speed_cap_mps' in config['simulation']:result['command_speed_cap_mps']=config['simulation']['command_speed_cap_mps']
    for key in ('parking_speed_cap_mps','parking_slowdown_distance_m','parking_speed_transition_m'):
        if key in config['simulation']:result[key]=config['simulation'][key]
    if 'maneuver_speed_profile' in config['simulation']:
        result['maneuver_speed_profile']=copy.deepcopy(config['simulation']['maneuver_speed_profile'])
    if 'action_speed_scale' in config['simulation']:result['action_speed_scale']=config['simulation']['action_speed_scale']
    if encoding(config):result['action_encoding']=encoding(config)
    return result


def demonstration_weights(raw,actions,config):
    """Emphasize rare steering release, braking and final-stop decisions."""
    names=observation_contract(config)[1];actions=decode(config,actions)
    weights=np.where(np.abs(actions[:,1])<.05,2.,1.)
    distance=np.linalg.norm(raw[:,:2]*12.,axis=1)
    weights*=np.where(distance<.4,4.,1.)
    if 'last_target_steer/max' in names:
        sim=config['simulation'];cap=sim.get('command_speed_cap_mps',config['vehicle']['max_speed'])
        if 'parking_speed_cap_mps' in sim:
            fraction=np.clip((distance-sim['parking_slowdown_distance_m'])/sim['parking_speed_transition_m'],0.,1.)
            cap=sim['parking_speed_cap_mps']+(cap-sim['parking_speed_cap_mps'])*fraction
        if sim.get('maneuver_speed_profile') is not None:
            from .maneuver_speed import maneuver_cap
            cap=maneuver_cap(config,distance,raw[:,7]*config['vehicle']['max_steer'],
                             actions[:,0]*config['vehicle']['max_steer'])
        speed_scale=cap if sim.get('action_speed_scale')=='command_cap' else config['vehicle']['max_speed']
        previous_speed=raw[:,names.index('last_target_speed/max')]*config['vehicle']['max_speed']
        changed=(np.abs(actions[:,0]-raw[:,names.index('last_target_steer/max')])>.15)
        changed|=np.abs(actions[:,1]*speed_scale-previous_speed)>.08
        weights*=np.where(changed,10.,1.)
    return weights.astype(np.float32)


def save_bundle(model, config, directory, norm=None):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    model.save(directory/'model.zip')
    if norm is not None:norm.save(directory/'vecnormalize.pkl')
    (directory/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    versions={p:importlib.metadata.version(p) for p in ('torch','numpy','gymnasium','stable-baselines3','pygame')}
    write_json(directory/'metadata.json',dict(format=1,preprocessing=fingerprint(config),
               timesteps=model.num_timesteps,versions=versions,python=platform.python_version(),
               model_sha256=hashlib.sha256((directory/'model.zip').read_bytes()).hexdigest(),
               normalization=norm is not None,seed=config['training']['seed'],
               source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}))


def load_policy(directory, config, device='cpu'):
    torch.set_num_threads(config['training']['threads'])
    directory=Path(directory);meta=json.loads((directory/'metadata.json').read_text())
    if meta['preprocessing']!=fingerprint(config):raise ValueError('Observation schema/scales changed: retraining required')
    if hashlib.sha256((directory/'model.zip').read_bytes()).hexdigest()!=meta['model_sha256']:
        raise ValueError('Model/checkpoint hash mismatch')
    model=PPO.load(directory/'model.zip',device=device);model.policy.set_training_mode(False)
    norm=None
    if meta['normalization']:
        norm=VecNormalize.load(directory/'vecnormalize.pkl',DummyVecEnv([lambda:ParkingEnv(config)]))
        norm.training=False;norm.norm_reward=False
    return model,norm


def fixed_cases(path):
    data=json.loads(Path(path).read_text())
    if data.get('split') not in ('held_out','validation'):raise ValueError('Expected separate validation/held_out manifest')
    return data['cases']


def evaluate(model, config, cases, norm=None, stage_limit=5, source='truth', record=None, render=False, deterministic=True,env_factory=ParkingEnv):
    """Independent explicit starts; frozen policy, with a declared inference mode."""
    c=copy.deepcopy(config);c['perception']['source']=source
    env=env_factory(c,render_mode='human' if render else None);rows=[]
    if model is not None:model.policy.set_training_mode(False)
    rng=torch.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        for case in cases:
            if case['stage']>stage_limit:continue
            if not deterministic:torch.manual_seed(case['seed']+30000)
            obs,info=env.reset(seed=case['seed'],options=case['options']|{'stage':case['stage']})
            total=0.;trajectory=[];steering_limits=0;ready_seen=False;ready_departures=0
            for step_index in range(int(np.ceil(c['simulation']['horizon']/c['simulation']['dt']))+2):
                if model is not None and not deterministic and model.use_sde and step_index%max(1,model.sde_sample_freq)==0:
                    model.policy.reset_noise()
                if model is None:action=encode(c,np.zeros(2,np.float32))
                else:
                    normalized=norm.normalize_obs(obs.copy()) if norm is not None else obs
                    action,_=model.predict(normalized,deterministic=deterministic)
                steering_limits+=int(abs(float(decode(config,action)[0]))>=.95)
                ready_before=bool(env.parking_pose_ready()) if hasattr(env,'parking_pose_ready') else False
                ready_seen |= ready_before
                obs,reward,term,trunc,info=env.step(action);total+=reward
                if ready_before and not env.parking_pose_ready() and info['reason']!='success':ready_departures+=1
                trajectory.append(dict(action=np.asarray(action).tolist(),state=info['state'],
                                       time=info['elapsed'],reward=reward,terms=info['reward_terms']))
                if term or trunc:break
            rows.append(dict(case=case['name'],stage=case['stage'],seed=case['seed'],
                             target_id=info['target_id'],parking_style=info['parking_style'],region_id=info['region_id'],
                             reward=total,steering_limit_fraction=steering_limits/len(trajectory),**{k:info[k] for k in ('reason','position_error','angle_error','elapsed','gear_switches',
                                                               'line_contact_seconds','line_crossings','center_error_m',
                                                               'left_clearance_m','right_clearance_m','center_quality')}))
            if 'unproductive_stop_seconds' in info:
                rows[-1].update({k:info[k] for k in ('unproductive_stop_seconds','longest_unproductive_stop_s','protected_stop_seconds')})
            if case.get('task_group'):rows[-1]['task_group']=case['task_group']
            if 'boundary_near_seconds' in info:rows[-1]['boundary_near_seconds']=info['boundary_near_seconds']
            if 'correction_total_bonus' in info:
                rows[-1]['correction_total_bonus']=info['correction_total_bonus']
            if 'map_key'in info:
                rows[-1].update({k:info[k]for k in ('map_key','map_split','curriculum_stage')})
                if 'sampled_curriculum_stage'in info:rows[-1]['sampled_curriculum_stage']=info['sampled_curriculum_stage']
            if hasattr(env,'parking_pose_ready'):
                rows[-1].update(parking_ready_seen=ready_seen,parking_ready_departures=ready_departures,
                                parking_ready_failure=ready_seen and info['reason']!='success')
            if record is not None:
                write_json(Path(record)/f"{case['name']}.json",dict(format=1,config=c,seed=case['seed'],policy_mode='deterministic' if deterministic else 'stochastic',
                           options=case['options']|{'stage':case['stage']},initial=env.initial_state,steps=trajectory))
    finally:
        env.close();torch.set_rng_state(rng)
        if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
    return evaluation_result(rows,c,deterministic,source)


def evaluation_result(rows,config,deterministic=True,source='truth'):
    summaries={}
    for stage in sorted({r['stage'] for r in rows}):
        summaries[str(stage)]=summarize([r for r in rows if r['stage']==stage])
    result=dict(source=source,horizon_seconds=config['simulation']['horizon'],policy_mode='deterministic' if deterministic else 'stochastic',
                aggregate=summarize(rows),stages=summaries,episodes=rows,
                styles={style:summarize([r for r in rows if r['parking_style']==style]) for style in sorted({r['parking_style'] for r in rows})},
                targets={target:summarize([r for r in rows if r['target_id']==target]) for target in sorted({r['target_id'] for r in rows})},
                regions={region:summarize([r for r in rows if r['region_id']==region]) for region in sorted({r['region_id'] for r in rows})})
    if any('task_group' in r for r in rows):
        result['task_groups']={group:summarize([r for r in rows if r.get('task_group')==group])
            for group in sorted({r['task_group'] for r in rows if 'task_group' in r})}
    if any('map_key'in r for r in rows):
        result['maps']={key:summarize([r for r in rows if r.get('map_key')==key])
            for key in sorted({r['map_key']for r in rows if'map_key'in r})}
    return result


def summarize(rows):
    n=len(rows)
    if not n:return {'attempts':0}
    successful=[r for r in rows if r['reason']=='success']
    center_errors=[r['center_error_m'] for r in rows if r.get('center_error_m') is not None]
    success_center_errors=[r['center_error_m'] for r in successful if r.get('center_error_m') is not None]
    stop_metrics={}
    if all('unproductive_stop_seconds' in r for r in rows):
        stop_metrics={f'mean_{key}':float(np.mean([r[key] for r in rows])) for key in
            ('unproductive_stop_seconds','longest_unproductive_stop_s','protected_stop_seconds')}
        stop_metrics['policy_stall_rate']=sum(r['reason']=='policy_stall' for r in rows)/n
    if all('boundary_near_seconds' in r for r in rows):
        stop_metrics['mean_boundary_near_seconds']=float(np.mean([r['boundary_near_seconds'] for r in rows]))
    return dict(attempts=n,success_rate=len(successful)/n,**stop_metrics,
                clean_success_rate=sum(r['reason']=='success' and r.get('line_crossings',0)==0 for r in rows)/n,
                mean_center_error_m=float(np.mean(center_errors)) if center_errors else None,
                mean_success_center_error_m=float(np.mean(success_center_errors)) if success_center_errors else None,
                collision_rate=sum(r['reason']=='collision' for r in rows)/n,
                timeout_rate=sum(r['reason']=='timeout' for r in rows)/n,
                out_of_bounds_rate=sum(r['reason']=='out_of_bounds' for r in rows)/n,
                maneuver_departure_rate=sum(r['reason']=='maneuver_departure' for r in rows)/n,
                line_violation_rate=sum(r.get('line_crossings',0)>0 for r in rows)/n,
                mean_line_contact_seconds=float(np.mean([r.get('line_contact_seconds',0.) for r in rows])),
                mean_line_crossings=float(np.mean([r.get('line_crossings',0) for r in rows])),
                mean_success_parking_time_s=float(np.mean([r['elapsed'] for r in successful])) if successful else None,
                **({'mean_steering_limit_fraction':float(np.mean([r['steering_limit_fraction'] for r in rows]))} if all('steering_limit_fraction' in r for r in rows) else {}),
                **{f'mean_{key}':float(np.mean([r[key] for r in rows])) for key in
                   ('position_error','angle_error','elapsed','gear_switches')})


class TimedPPO(PPO):
    def _update_learning_rate(self, optimizers):
        super()._update_learning_rate(optimizers)
        for optimizer in optimizers if isinstance(optimizers,list) else [optimizers]:
            for group in optimizer.param_groups:
                group['lr']*=group.get('parking_lr_scale',1.)

    def _excluded_save_params(self):
        return super()._excluded_save_params()+['_anchor_x','_anchor_y','_anchor_weights','_anchor_settings','_anchor_sampling_weights','_anchor_is_transferred','_task_rehearsal']

    def configure_task_rehearsal(self,config,norm):
        self._task_rehearsal=None
        if config['training'].get('task_rehearsal'):
            from .task_rehearsal import TaskRehearsal
            self._task_rehearsal=TaskRehearsal(config,norm,self.policy,self.num_timesteps)

    def configure_demonstration_anchor(self,config,norm):
        settings=config['training'].get('demonstration_anchor')
        self._anchor_settings=settings
        self._anchor_updates=0
        self._anchor_loss=None
        self._anchor_sampling_weights=None
        self._anchor_is_transferred=None
        self._exploration_bounds=config['training'].get('exploration_std_bounds')
        self._categorical_actions=bool(encoding(config))
        if not settings:return
        directory=Path(settings['dataset']);path=directory/'train.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=settings['sha256']:
            raise ValueError('Demonstration anchor hash mismatch')
        description=json.loads((directory/'dataset.json').read_text())
        if description['preprocessing']!=fingerprint(config):raise ValueError('Demonstration anchor schema differs')
        if not config['training'].get('freeze_obs_normalization',False):
            raise ValueError('Demonstration anchor requires frozen training-only normalization')
        with np.load(path) as data:
            raw=data['observations'];actions=data['actions']
            weights=demonstration_weights(raw,actions,config)
            if settings.get('normalize_event_weights_by_pool',False):
                if 'is_transferred' not in data or data['is_transferred'].shape!=(len(raw),):
                    raise ValueError('Pool normalization requires transfer sample labels')
                labels=data['is_transferred'].astype(bool)
                for pool in (labels,~labels):
                    if not pool.any():raise ValueError('Pool normalization requires both demonstration pools')
                    weights[pool]/=weights[pool].mean()
            self._anchor_x=torch.as_tensor(norm.normalize_obs(raw) if norm is not None else raw,device=self.device)
            self._anchor_y=torch.as_tensor(actions,device=self.device)
            self._anchor_weights=torch.as_tensor(weights,dtype=torch.float32,device=self.device)
            if settings.get('use_sampling_weights',False):
                probabilities=data['sampling_weights']
                if probabilities.shape!=(len(raw),) or not np.isfinite(probabilities).all() or np.any(probabilities<=0):
                    raise ValueError('Invalid demonstration sampling weights')
                self._anchor_sampling_weights=torch.as_tensor(probabilities/probabilities.sum(),dtype=torch.float32,device=self.device)
                if 'is_transferred' in data:
                    if data['is_transferred'].shape!=(len(raw),):raise ValueError('Invalid transfer sample labels')
                    self._anchor_is_transferred=torch.as_tensor(data['is_transferred'],dtype=torch.bool,device=self.device)

    def train(self):
        begin=time.perf_counter()
        super().train()
        settings=getattr(self,'_anchor_settings',None)
        if settings:
            parameters=list(self.policy.mlp_extractor.policy_net.parameters())+list(self.policy.action_net.parameters())
            transferred_samples=0;anchor_samples=0
            for _ in range(settings['steps']):
                probabilities=getattr(self,'_anchor_sampling_weights',None)
                indices=(torch.multinomial(probabilities,settings['batch_size'],replacement=True) if probabilities is not None
                         else torch.randint(len(self._anchor_x),(settings['batch_size'],),device=self.device))
                transfer=getattr(self,'_anchor_is_transferred',None)
                if transfer is not None:
                    transferred_samples+=int(transfer[indices].sum());anchor_samples+=len(indices)
                distribution=self.policy.get_distribution(self._anchor_x[indices])
                action_weights=torch.as_tensor(settings.get('action_weights',[1.,4.]),device=self.device)
                if self._categorical_actions:
                    errors=torch.stack([-head.log_prob(self._anchor_y[indices,i].long())
                        for i,head in enumerate(distribution.distribution)],dim=1)
                    mse=(errors*action_weights).mean(1)
                else:
                    prediction=distribution.get_actions(deterministic=True)
                    mse=((prediction-self._anchor_y[indices]).square()*action_weights).mean(1)
                loss=settings['coefficient']*(mse*self._anchor_weights[indices]).mean()
                self.policy.optimizer.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters,self.max_grad_norm)
                self.policy.optimizer.step()
                self._anchor_updates+=1
            self._anchor_loss=float(loss.detach())
            self.logger.record('train/demonstration_anchor_loss',float(loss.detach()))
            self.logger.record('train/demonstration_anchor_updates',self._anchor_updates)
            if anchor_samples:self.logger.record('train/demonstration_transferred_fraction',transferred_samples/anchor_samples)
            if self.use_sde and self._exploration_bounds:
                with torch.no_grad():
                    latent=self.policy.mlp_extractor.forward_actor(self.policy.extract_features(self._anchor_x[:2048]))
                    rms=max(1e-3,float(torch.sqrt(latent.square().sum(1).mean())))
                    low,high=self._exploration_bounds
                    self.policy.log_std.clamp_(math.log(low/rms),math.log(high/rms))
        if getattr(self,'_task_rehearsal',None) is not None:self._task_rehearsal.apply(self)
        self.update_seconds=getattr(self,'update_seconds',[])+[time.perf_counter()-begin]


class ExperimentCallback(BaseCallback):
    def __init__(self, config, output, cases, env_factory=ParkingEnv,continuation=None):
        super().__init__();self.c=config;self.output=Path(output);self.cases=cases
        self.env_factory=env_factory
        self.evaluations=[];self.good=0;self.eval_seconds=0.;self.peak_rss=0
        self.last_eval=0;self.last_checkpoint=0
        self.worker_count=int(config['training'].get('num_envs',1))
        self.worker_steps=[0]*self.worker_count
        self.continuation=continuation;self.start_snapshots=None
        self.reward_files=[];self.reward_writers=[];self.start_files=[]
        fields=(['step','position','angle','time','steering',
                   'gear','success','collision','out_of_bounds','line_contact','line_entry','center_progress','centered_success',
                   'center_error_m','left_clearance_m','right_clearance_m','reason','actual_speed','actual_steer','actual_gear',
                   'actual_x','actual_y','actual_yaw','elapsed','gear_switches','line_contact_seconds','line_crossings','line_hit_ids',
                   'action_steer','action_speed','command_steer','command_speed','target_valid','safety_stop','start_kind','target_id','parking_style','region_id']+
                   (['entry_progress','entry_violation','entry_complete','entry_progress_m','maneuver_phase'] if self.c['simulation'].get('forward_entry') else []))
        if self.worker_count>1:fields+=['global_step','env_id']
        if self.c['reward'].get('idle',0.)!=0.:fields+=['idle']
        if self.c['reward'].get('near_bay_pose_shaping'):fields+=['near_bay_pose']
        if self.c['reward'].get('hold_progress_weight',0.)!=0.:fields+=['hold_progress']
        if self.c.get('unproductive_stop_training'):
            fields+=['unproductive_stop','unproductive_stop_seconds','longest_unproductive_stop_s','protected_stop_seconds']
            if self.c['unproductive_stop_training'].get('stall_timeout_s'):fields+=['policy_stall']
        if self.c.get('multimap_training') or self.c.get('direct_ppo',{}).get('scenario_worker_pools') or self.c.get('direct_ppo',{}).get('scenario_worker_buckets'):fields+=['training_pool']
        if self.c.get('training_maneuver_limits'):
            fields+=['maneuver_excursion','maneuver_departure','maneuver_excess_m',
                     'maneuver_outside_s','maneuver_no_progress_s']
        if self.c.get('boundary_clearance_training'):
            fields+=['boundary_clearance','boundary_clearance_m','boundary_near_seconds']
        if self.c.get('alignment_correction_training'):
            fields+=['alignment_correction','correction_active','correction_angle_rad',
                     'correction_lateral_m','correction_total_bonus']
        if self.c.get('multimap_training'):fields+=['map_key','map_split','curriculum_stage','sampled_curriculum_stage']
        if self.c.get('multimap_training',{}).get('reverse_entry_progress'):
            fields+=['reverse_entry_progress','entry_boundary_approach','safe_reverse_approach']
        if self.c.get('multimap_training',{}).get('target_entry_bonus'):
            fields.append('target_entry_progress')
        if self.c.get('multimap_training',{}).get('repeated_short_shift'):
            fields.append('repeated_short_shift')
        if self.c.get('multimap_training',{}).get('maneuver_quality'):
            fields.extend(['maneuver_cycle','missed_parking_stop'])
        # Some multi-map episodes add this diagnostic reward term only when
        # the vehicle reaches a misaligned blocking pose. Keep the CSV schema
        # stable even when the term is absent on most steps.
        if self.c.get('multimap_training'):
            fields.append('misaligned_position_blocked')
        for worker in range(self.worker_count):
            directory=self.output if worker==0 else self.output/'workers'/f'env_{worker:03d}'
            directory.mkdir(parents=True,exist_ok=True)
            stream=(directory/'reward_terms.csv').open('w',newline='')
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore');writer.writeheader()
            self.reward_files.append(stream);self.reward_writers.append(writer)
            self.start_files.append((directory/'start_states.jsonl').open('w'))
        self.reward_file=self.reward_files[0];self.start_file=self.start_files[0]

    def _on_training_start(self):
        self.last_eval=self.model.num_timesteps;self.last_checkpoint=self.model.num_timesteps
        self.worker_steps=[self.model.num_timesteps]*self.worker_count
        if self.continuation is not None:
            self.start_snapshots=self.training_env.env_method('training_snapshot')
            if [r['digest'] for r in self.start_snapshots]!=[r['digest'] for r in self.continuation]:
                raise RuntimeError('Ongoing parking state changed while starting a new learning round')
            for worker,row in enumerate(self.continuation):
                if row['episode_step']==0:continue  # First natural step logs its ordinary start.
                clock=dict(global_step=self.model.num_timesteps+worker+1,env_id=worker) if self.worker_count>1 else {}
                pool=dict(training_pool=row['training_pool']) if 'training_pool' in row else {}
                if 'map_key'in row:pool.update(map_key=row['map_key'],curriculum_stage=row['curriculum_stage'])
                if 'sampled_curriculum_stage'in row:pool['sampled_curriculum_stage']=row['sampled_curriculum_stage']
                self.start_files[worker].write(json.dumps(dict(step=self.model.num_timesteps+1,**clock,**pool,
                    start_kind=row['start_kind'],target_id=row['target_id'],state=row['state'],goal=row['goal'],
                    parking_style=row['parking_style'],region_id=row['region_id'],
                    continued_from_previous_round=True,episode_initial_state=row['initial_state'],
                    carried_elapsed=row['elapsed'],carried_episode_step=row['episode_step']))+'\n')
                self.start_files[worker].flush()

    def close_logs(self):
        for stream in self.reward_files+self.start_files:
            if not stream.closed:stream.close()

    def _on_training_end(self):self.close_logs()

    def _on_step(self):
        cfg=self.c['training'];self.peak_rss=max(self.peak_rss,psutil.Process().memory_info().rss)
        for worker,(info,action) in enumerate(zip(self.locals['infos'],self.locals['clipped_actions'])):
            self.worker_steps[worker]+=1
            step=self.worker_steps[worker]
            clock=dict(global_step=self.num_timesteps-self.worker_count+worker+1,env_id=worker) if self.worker_count>1 else {}
            self.logger.record_mean('diagnostics/steering_limit_fraction',float(abs(decode(self.c,action)[0])>=.95))
            terms=info['reward_terms'];state=info['state']
            entry={key:info[key] for key in ('entry_complete','entry_progress_m','maneuver_phase')} if self.c['simulation'].get('forward_entry') else {}
            if self.c.get('training_maneuver_limits'):
                entry.update({key:info[key]for key in ('maneuver_excess_m','maneuver_outside_s','maneuver_no_progress_s')})
            if 'training_pool'in info:entry['training_pool']=info['training_pool']
            if self.c.get('unproductive_stop_training'):
                entry.update({key:info[key] for key in ('unproductive_stop_seconds','longest_unproductive_stop_s','protected_stop_seconds')})
            if self.c.get('boundary_clearance_training'):
                entry.update({key:info[key] for key in ('boundary_clearance_m','boundary_near_seconds')})
            if self.c.get('alignment_correction_training'):
                entry.update({key:info[key] for key in ('correction_active','correction_angle_rad',
                    'correction_lateral_m','correction_total_bonus')})
            if self.c.get('multimap_training'):
                entry.update({key:info[key]for key in ('map_key','map_split','curriculum_stage','sampled_curriculum_stage')})
            self.reward_writers[worker].writerow(dict(step=step,**clock,**terms,reason=info['reason'],
                    actual_speed=state['speed'],actual_steer=state['steer'],actual_gear=state['gear'],
                    actual_x=state['x'],actual_y=state['y'],actual_yaw=state['yaw'],
                    **{key:info[key] for key in ('elapsed','gear_switches','line_contact_seconds','line_crossings')},
                    line_hit_ids=json.dumps(info['line_hit_ids']),
                    action_steer=float(action[0]),action_speed=float(action[1]),
                    command_steer=float(decode(self.c,action)[0]),command_speed=float(decode(self.c,action)[1]),
                    **{key:info[key] for key in ('center_error_m','left_clearance_m','right_clearance_m')},
                    target_valid=info['target_valid'],safety_stop=info['safety_stop'],
                    start_kind=info['start_kind'],target_id=info['target_id'],parking_style=info['parking_style'],region_id=info['region_id'],**entry))
            if info['episode_step']==1:
                pool=dict(training_pool=info['training_pool'])if 'training_pool'in info else {}
                if 'map_key'in info:pool.update(map_key=info['map_key'],curriculum_stage=info['curriculum_stage'])
                if 'sampled_curriculum_stage'in info:pool['sampled_curriculum_stage']=info['sampled_curriculum_stage']
                self.start_files[worker].write(json.dumps(dict(step=step,**clock,**pool,start_kind=info['start_kind'],
                                      target_id=info['target_id'],state=info['initial_state'],goal=info['goal'],
                                      parking_style=info['parking_style'],region_id=info['region_id']))+'\n')
                self.start_files[worker].flush()
            for name,value in terms.items():self.logger.record_mean('reward/'+name,value)
        stop_file=cfg.get('stop_file')
        if stop_file and Path(stop_file).exists():
            self.stop_reason='stop_requested';return False
        norm=self.model.get_vec_normalize_env()
        if self.num_timesteps-self.last_checkpoint>=cfg['checkpoint_every']:
            save_bundle(self.model,self.c,self.output/f'checkpoint_{self.num_timesteps}',norm)
            self.last_checkpoint=self.num_timesteps
        if self.num_timesteps-self.last_eval>=cfg['eval_every']:
            begin=time.perf_counter();stage=self.training_env.get_attr('stage')[0]
            # A validation manifest drives curriculum. Final test uses a separate file.
            selected=[]
            for level in range(1,stage+1):selected.extend([r for r in self.cases if r['stage']==level][:cfg['eval_episodes']])
            source=self.c['perception']['source']
            deterministic=cfg.get('eval_deterministic',True)
            result=evaluate(self.model,self.c,selected,norm,stage_limit=stage,source=source,deterministic=deterministic,env_factory=self.env_factory)
            if source!='truth':result['truth_reference']=evaluate(self.model,self.c,selected,norm,stage_limit=stage,source='truth',deterministic=deterministic,env_factory=self.env_factory)
            self.model.policy.set_training_mode(True)
            result.update(timesteps=self.num_timesteps,stage=stage)
            self.evaluations.append(result);write_json(self.output/'validation.json',self.evaluations)
            current=result['stages'].get(str(stage),{}).get('success_rate',0)
            retention=all(v['success_rate']>=cfg['retention_success'] for k,v in result['stages'].items() if int(k)<stage)
            if 'truth_reference' in result:
                retention=retention and all(v['success_rate']>=cfg['retention_success'] for v in result['truth_reference']['stages'].values())
            self.good=self.good+1 if current>=cfg['promotion_success'] and retention else 0
            if cfg['curriculum'] and self.good>=cfg['promotion_checks'] and stage<5:
                self.training_env.env_method('set_stage',stage+1);self.good=0
                self.c['simulation']['stage']=stage+1
            self.eval_seconds+=time.perf_counter()-begin;self.last_eval=self.num_timesteps
            self.logger.record('validation/success_rate',result['aggregate']['success_rate'])
            for level,metrics in result['stages'].items():
                self.logger.record(f'validation_stage_{level}/success_rate',metrics['success_rate'])
                self.logger.record(f'validation_stage_{level}/position_error_m',metrics['mean_position_error'])
        return True


def create_training_env(factory,config,index,count):
    env=factory(config)
    if hasattr(env,'set_worker_index'):env.set_worker_index(index,count)
    return env


def _apply_base_actor_lr_scale(model, c, norm=None):
    spec=c['training'].get('policy_kwargs',{}).get('parallel_spec') or {}
    from .parallel_residual_policy import ParallelResidualPolicy, configure_policy_rates, install_unclipped_residual
    if isinstance(model.policy, ParallelResidualPolicy) and spec.get('unclipped_residual'):
        install_unclipped_residual(model, norm)
    if isinstance(model.policy, ParallelResidualPolicy) and model.policy.parallel_spec.get('separate_actor'):
        configure_policy_rates(model, spec)


def _training_state(c,output,resume,factory):
    cfg=c['training'];torch.set_num_threads(cfg['threads'])
    count=int(cfg.get('num_envs',1))
    if count<1:raise ValueError('num_envs must be positive')
    if count==1:base=DummyVecEnv([lambda:Monitor(create_training_env(factory,c,0,1),str(output/'episodes.csv'))])
    else:base=VecMonitor(SubprocVecEnv([lambda index=index:create_training_env(factory,c,index,count) for index in range(count)],start_method='spawn'),filename=str(output/'episodes.csv'))
    base.seed(cfg['seed'])
    norm=None
    model_type=TimedPPO
    if cfg.get('algorithm')=='guarded_ppo_v1':
        from .guarded_ppo import GuardedPPO
        model_type=GuardedPPO
    if resume:
        old_model,old_norm=load_policy(resume,c,cfg['device'])
        if bool(old_norm)!=bool(cfg['vec_normalize']):raise ValueError('Normalization mode differs from checkpoint')
        if old_norm is not None:
            old_norm.close();norm=VecNormalize.load(Path(resume)/'vecnormalize.pkl',base)
            norm.training=not cfg.get('freeze_obs_normalization',False)
        model=model_type.load(Path(resume)/'model.zip',env=norm or base,device=cfg['device'],
                           **{key:cfg[key] for key in ('learning_rate','n_steps','batch_size','n_epochs',
                                                      'gamma','gae_lambda','ent_coef','seed')},
                           **{key:cfg[key] for key in ('target_kl','use_sde','sde_sample_freq') if key in cfg})
        del old_model
        _apply_base_actor_lr_scale(model, c, norm)
        # Restoring stronger weights must not rewind the real interaction clock.
        floor=int(cfg.get('resume_timestep_floor',0))
        if floor<0:raise ValueError('Negative resume timestep floor')
        model.num_timesteps=max(model.num_timesteps,floor)
    else:
        if cfg['vec_normalize']:norm=VecNormalize(base,norm_obs=True,norm_reward=False)
        model=model_type('MlpPolicy',norm or base,device=cfg['device'],seed=cfg['seed'],
                      learning_rate=cfg['learning_rate'],n_steps=cfg['n_steps'],batch_size=cfg['batch_size'],
                      n_epochs=cfg['n_epochs'],gamma=cfg['gamma'],gae_lambda=cfg['gae_lambda'],ent_coef=cfg['ent_coef'],
                      target_kl=cfg.get('target_kl'),
                      use_sde=cfg.get('use_sde',False),sde_sample_freq=cfg.get('sde_sample_freq',-1),
                      policy_kwargs=dict(net_arch=cfg['net_arch'],activation_fn={'tanh':torch.nn.Tanh,'relu':torch.nn.ReLU}[cfg.get('activation','tanh')],
                                         **cfg.get('policy_kwargs',{})),verbose=0)
    return base,norm,model


class TrainingSession:
    """One PPO/VecEnv instance across rounds; evaluations use separate envs."""
    def __init__(self):
        self.base=self.norm=self.model=None;self.config=None;self.factory=None
        self.last_bundle=None;self.closed=False

    def snapshots(self):
        return self.base.env_method('training_snapshot') if self.base is not None and self.model._last_obs is not None else None

    def prepare(self,c,output,resume,factory):
        if self.closed:raise RuntimeError('Training session already closed')
        if self.model is None:
            self.base,self.norm,self.model=_training_state(c,output,resume,factory)
            self.factory=factory
        else:
            if factory is not self.factory:raise ValueError('Persistent training factory cannot change mid-session')
            for key in ('vehicle','layout','reward','simulation','observation','perception',
                        'boundary_clearance_training','unproductive_stop_training','training_maneuver_limits',
                        'alignment_correction_training'):
                if c.get(key)!=self.config.get(key):raise ValueError('Mid-session physical/reward change: '+key)
            for key in ('num_envs','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef','vec_normalize','freeze_obs_normalization'):
                if c['training'].get(key)!=self.config['training'].get(key):raise ValueError('Mid-session PPO setting change: '+key)
            if c['training']['learning_rate']!=self.config['training']['learning_rate']:
                rate=float(c['training']['learning_rate']);old_rate=float(self.config['training']['learning_rate'])
                retention=c['training'].get('maneuver_retention') or {}
                backoff=retention.get('learning_rate_backoff')
                recovery=retention.get('learning_rate_recovery')
                down=bool(backoff) and np.isfinite(rate) and float(backoff['minimum'])<=rate<old_rate
                up=bool(recovery) and np.isfinite(rate) and old_rate<rate<=float(recovery['maximum'])
                if not (down or up):
                    raise ValueError('Mid-session PPO setting change: learning_rate')
                self.model.learning_rate=rate;self.model._setup_lr_schedule()
            if c['training'].get('stability_guard')!=self.config['training'].get('stability_guard'):
                raise ValueError('Mid-session stability guard change')
            adjustable = ('start_stage','entry_mix_level','parallel_alignment_level')
            if {k:v for k,v in c.get('multimap_training',{}).items()if k not in adjustable}!={k:v for k,v in self.config.get('multimap_training',{}).items()if k not in adjustable}:
                raise ValueError('Mid-session map catalog change')
            mix_level = c.get('multimap_training', {}).get('entry_mix_level', 0)
            if mix_level != self.config.get('multimap_training', {}).get('entry_mix_level', 0):
                self.base.env_method('set_entry_mix_level', mix_level)
            alignment_level = c.get('multimap_training', {}).get('parallel_alignment_level', 0)
            if alignment_level != self.config.get('multimap_training', {}).get('parallel_alignment_level', 0):
                self.base.env_method('set_parallel_alignment_level', alignment_level)
            if Path(resume).resolve()!=Path(self.last_bundle).resolve():
                # Existing best-policy/rollback decisions remain effective.
                # Restore only neural/optimizer weights, retaining live VecEnv,
                # observations, episode masks, interaction clock and RNG streams.
                with self.evaluation_guard(Path(output)/'weight_restore_continuity.json'):
                    restored,restored_norm=load_policy(resume,c,c['training']['device'])
                    try:
                        if bool(restored_norm)!=bool(self.norm):raise ValueError('Rollback normalization differs')
                        if self.norm is not None:
                            left=self.norm.obs_rms;right=restored_norm.obs_rms
                            if (left.count!=right.count or not np.array_equal(left.mean,right.mean)
                                    or not np.array_equal(left.var,right.var)):
                                raise ValueError('Episode-preserving rollback requires matching frozen observation statistics')
                        _apply_base_actor_lr_scale(restored, c, restored_norm)
                        self.model.policy.load_state_dict(restored.policy.state_dict())
                        self.model.policy.optimizer.load_state_dict(restored.policy.optimizer.state_dict())
                        _apply_base_actor_lr_scale(self.model, c, self.norm)
                        self.model._update_learning_rate(self.model.policy.optimizer)
                        self.model._n_updates=restored._n_updates
                        guard=getattr(self.model,'_actor_update_guard',None)
                        if guard is not None:guard.optimizer.state.clear()
                    finally:
                        if restored_norm is not None:restored_norm.close()
                write_json(Path(output)/'weights_restored.json',dict(source=str(resume),
                    live_episodes_preserved=True,timesteps=self.model.num_timesteps))
            reset={key:copy.deepcopy(c[key]) for key in ('direct_ppo','generalization_training') if key in c}
            previous={key:self.config[key] for key in reset}
            if reset!=previous:self.base.env_method('queue_training_reset',reset)
        self.config=copy.deepcopy(c)
        return self.base,self.norm,self.model

    @contextmanager
    def evaluation_guard(self,path):
        before=self.snapshots();torch_rng=torch.get_rng_state();numpy_rng=np.random.get_state();python_rng=random.getstate()
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        try:yield
        finally:
            torch.set_rng_state(torch_rng);np.random.set_state(numpy_rng);random.setstate(python_rng)
            if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
            after=self.snapshots()
            if before is not None and [r['digest'] for r in before]!=[r['digest'] for r in after]:
                raise RuntimeError('Evaluation changed the active parking environments')
            path=Path(path);rows=json.loads(path.read_text()) if path.exists() else []
            rows.append(dict(timesteps=self.model.num_timesteps if self.model is not None else None,
                environments_unchanged=True,global_rng_restored=True,before=before,after=after))
            write_json(path,rows)

    def close(self):
        if self.closed:return
        try:
            if self.base is not None:(self.norm or self.base).close()
        except (EOFError,BrokenPipeError,ConnectionResetError):
            # A dead rollout worker cannot acknowledge SubprocVecEnv.close().
            # Reap the remaining children without hiding the original training
            # exception behind a second shutdown exception.
            raw=self.base
            while hasattr(raw,'venv'):raw=raw.venv
            processes=getattr(raw,'processes',[])
            for process in processes:
                if process.is_alive():process.terminate()
            for process in processes:
                process.join(timeout=2.)
                if process.is_alive():process.kill();process.join(timeout=2.)
            for remote in getattr(raw,'remotes',[]):remote.close()
            if raw is not None:raw.closed=True
        finally:self.closed=True


def train(config, output, steps, validation, resume=None, env_factory=None,session=None):
    output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('Output directory must be new; use a new directory with --resume')
    output.mkdir(parents=True,exist_ok=True)
    c=copy.deepcopy(config);cfg=c['training'];factory=env_factory or ParkingEnv
    if session is None:base,norm,model=_training_state(c,output,resume,factory)
    else:
        cfg['persistent_session']=True
        base,norm,model=session.prepare(c,output,resume,factory)
    count=int(cfg.get('num_envs',1));before=session.snapshots() if session is not None else None
    model.configure_demonstration_anchor(c,norm)
    model.configure_task_rehearsal(c,norm)
    if hasattr(model,'configure_guard'):model.configure_guard(c,norm)
    model.set_logger(configure(str(output),['csv','tensorboard']))
    model.update_seconds=[]  # instrument this invocation, excluding loaded history
    save_bundle(model,c,output/'initial',norm)
    if json.loads(Path(validation).read_text())['split']!='validation':raise ValueError('Curriculum requires validation split, not the final held_out test')
    callback=ExperimentCallback(c,output,fixed_cases(validation),env_factory=factory,continuation=before);start_steps=model.num_timesteps
    begin=time.perf_counter()
    try:
        model.learn(total_timesteps=steps,reset_num_timesteps=False if session is not None else not bool(resume),callback=callback)
        elapsed=time.perf_counter()-begin
        save_bundle(model,c,output/'final',norm)
        updates=getattr(model,'update_seconds',[])
        report=dict(wall_seconds=elapsed,requested_steps=steps,environment_steps=model.num_timesteps-start_steps,
                    num_envs=count,total_rollout_steps=cfg['n_steps']*count,
                    displayed_env_id=0,per_env_action_steps=[step-start_steps for step in callback.worker_steps],
                    initial_timesteps=start_steps,final_timesteps=model.num_timesteps,
                    steps_per_second=(model.num_timesteps-start_steps)/elapsed,update_seconds=updates,
                    total_update_seconds=sum(updates),validation_seconds=callback.eval_seconds,
                    peak_sampled_rss_mb=callback.peak_rss/1024**2,device=str(model.device),
                    final_stage=base.get_attr('stage')[0],evaluations=callback.evaluations,
                    demonstration_anchor_updates=model._anchor_updates,
                    demonstration_anchor_loss=model._anchor_loss,
                    task_rehearsal=copy.deepcopy(model._task_rehearsal.statistics) if model._task_rehearsal is not None else {},
                    stability_guard=copy.deepcopy(model._actor_update_guard.last)if getattr(model,'_actor_update_guard',None)is not None else {},
                    stop_reason=getattr(callback,'stop_reason',None))
        write_json(output/'benchmark.json',report)
        if session is not None:
            session.last_bundle=str(output/'final')
            after=session.snapshots();raw=base.venv if isinstance(base,VecMonitor) else base
            report['persistent_session']=True
            write_json(output/'round_state.json',dict(environment_reused=before is not None,
                model_object_id=id(model),environment_object_id=id(base),
                worker_pids=[p.pid for p in getattr(raw,'processes',[])],
                before=before,at_training_start=callback.start_snapshots,after=after))
            write_json(output/'benchmark.json',report)
        return report
    finally:
        callback.close_logs()
        if session is None:(norm or base).close()
        else:model.logger.close()


def exploration(config, samples=96):
    """Stochastic policy outputs AND physical responses to held samples."""
    torch.set_num_threads(config['training']['threads'])
    env=ParkingEnv(config);env.action_space.seed(17)
    model=PPO('MlpPolicy',env,seed=17,n_steps=32,batch_size=32,device='cpu',
              policy_kwargs=dict(net_arch=[64,64]),verbose=0)
    obs,_=env.reset(seed=17);actions=[];movements=[]
    for i in range(samples):
        action,_=model.predict(obs,deterministic=False);actions.append(action.tolist())
        obs,_=env.reset(seed=i+1000);initial=env.state.x
        for _ in range(25):
            obs,_,t,tr,_=env.step(action)
            if t or tr:break
        movements.append([env.state.x-initial,env.state.steer,env.state.gear])
    env.close();a=np.array(actions);m=np.array(movements)
    return dict(samples=samples,action_mean=a.mean(0).tolist(),action_std=a.std(0).tolist(),
                command_forward=int((a[:,1]>.1).sum()),command_reverse=int((a[:,1]<-.1).sum()),
                actual_forward=int((m[:,0]>.05).sum()),actual_reverse=int((m[:,0]<-.05).sum()),
                actual_left=int((m[:,1]>.05).sum()),actual_right=int((m[:,1]<-.05).sum()),
                held_action_seconds=25*config['simulation']['dt'],actions=actions,physical_responses=m.tolist())
