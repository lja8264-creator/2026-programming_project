"""Offline 2-D approach -> stopped handoff -> immutable learned rear policy.

No MORAI commands. The finite handoff neighbourhood is empirical evidence,
not a reachability guarantee. Privileged planning/validation never enters the
learned approach observation; the rear policy receives its original encoder.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import gymnasium as gym
import numpy as np
from .env import ParkingEnv,load_config
from .geometry import rotation,wrap
from .learning import load_policy,write_json
from .providers import observation_contract


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative_pose(obs):
    difference=math.atan2(float(obs[2]),float(obs[3]))
    xy=-(np.asarray(obs[:2],float)*12.)@rotation(difference)
    return np.r_[xy,-difference]


def stopped_action(obs):return np.array([float(obs[7]),0.],np.float32)


class FrozenRear:
    def __init__(self,bundle,config):
        self.bundle=Path(bundle).resolve();source=load_config(self.bundle/'config.yaml')
        old_names=observation_contract(source)[1];names=observation_contract(config)[1]
        if names[:len(old_names)]!=old_names or source['vehicle']!=config['vehicle'] or source['simulation']['dt']!=config['simulation']['dt']:
            raise ValueError('Rear observation/action/vehicle contract differs')
        self.model,self.norm=load_policy(self.bundle,source);self.size=len(old_names)
        self.model.policy.set_training_mode(False)
        self.identity=dict(bundle=str(self.bundle),model_sha256=digest(self.bundle/'model.zip'),
            norm_sha256=digest(self.bundle/'vecnormalize.pkl') if self.norm is not None else None)
    def predict(self,obs):
        raw=np.asarray(obs[:self.size],np.float32).copy()
        if self.norm is not None:raw=self.norm.normalize_obs(raw)
        return self.model.predict(raw,deterministic=True)[0]
    def close(self):
        if self.norm is not None:self.norm.close()


class HandoffGate:
    """Only measured inputs and an explicitly validated bay-specific target."""
    def __init__(self,bank,vehicle):self.b=bank;self.c=vehicle;self.reset()
    def reset(self):self.held=0.;self.last_valid=False
    def update(self,obs,target_id,dt):
        if not np.isfinite(obs).all() or not math.isfinite(dt) or dt<=0:
            self.reset();return False
        okay=self.contains(obs,target_id)
        self.held=self.held+dt if okay and self.last_valid else 0.
        self.last_valid=okay
        return okay and self.held+1e-9>=self.b['stop_hold_s']
    def contains(self,obs,target_id):
        if not np.isfinite(obs).all():return False
        b=self.b;p=relative_pose(obs);error=p-np.asarray(b['local_pose']);error[2]=wrap(error[2])
        return bool(target_id==b['target_id'] and obs[25]>.5 and obs[26]*5<=b['max_age_s']
            and obs[27]<=b['max_position_sigma_m'] and obs[28]*.5<=b['max_yaw_sigma_rad']
            and np.max(np.abs(error[:2]))<=b['position_tolerance_m'] and abs(error[2])<=b['yaw_tolerance_rad']
            and abs(obs[6]*self.c['max_speed'])<=b['stop_speed_mps']
            and abs(obs[7]*self.c['max_steer'])<=b['steer_tolerance_rad'])


def approach_observation(obs,bank):
    p=relative_pose(obs);desired=np.asarray(bank['local_pose'])
    local=(desired[:2]-p[:2])@rotation(p[2]);a=wrap(desired[2]-p[2])
    return np.r_[obs,np.clip([local[0]/12,local[1]/12,math.sin(a),math.cos(a)],-1,1)].astype(np.float32)


def approach_contract(config):
    from .learning import fingerprint
    return dict(base=fingerprint(config),append=['handoff_x/12','handoff_y/12','sin_handoff_yaw','cos_handoff_yaw'])


class FrozenApproach:
    """Inference adapter with the exact saved approach preprocessing."""
    def __init__(self,model_path,config,bank,bundle):
        from stable_baselines3 import PPO
        from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
        root=Path(model_path);meta=json.loads((root/'metadata.json').read_text())
        if meta.get('preprocessing')!=approach_contract(config) or meta['bank_sha256']!=digest(bank) or meta['rear_model_sha256']!=digest(Path(bundle)/'model.zip'):
            raise ValueError('Approach preprocessing or hierarchy differs')
        self.model=PPO.load(root/'model.zip',device='cpu');self.model.policy.set_training_mode(False)
        self.norm=VecNormalize.load(root/'vecnormalize.pkl',DummyVecEnv([lambda:ApproachEnv(config,bank,bundle)]))
        self.norm.training=False;self.norm.norm_reward=False
    def predict(self,obs,deterministic=True):return self.model.predict(self.norm.normalize_obs(obs.copy()),deterministic=deterministic)
    def close(self):self.norm.close()


class ConnectedController:
    """One-way transfer. No environment reset, teleport, or rear-model update."""
    def __init__(self,approach,rear,bank,vehicle):
        self.approach=approach;self.rear=rear;self.bank=bank;self.vehicle=vehicle
        self.gate=HandoffGate(bank,vehicle);self.phase='approach';self.switches=0
    def predict(self,obs,target_id,dt):
        b=self.bank
        if (not np.isfinite(obs).all() or target_id!=b['target_id'] or obs[25]<=.5
            or obs[26]*5>b['max_age_s'] or obs[27]>b['max_position_sigma_m'] or obs[28]*.5>b['max_yaw_sigma_rad']):
            self.gate.reset();return np.zeros(2,np.float32)
        if self.phase=='approach' and self.gate.update(obs,target_id,dt):
            self.phase='rear';self.switches+=1
        if self.phase=='rear':return self.rear.predict(obs)
        return self.approach.predict(approach_observation(obs,b),deterministic=True)[0]


def suffix(env,obs,rear):
    steps=[];total=0.
    while not env.done:
        action=rear.predict(obs);obs,reward,t,u,info=env.step(action);total+=reward
        steps.append(dict(action=action.tolist(),state=info['state'],time=info['elapsed'],reward=reward,terms=info['reward_terms']))
    return obs,total,info,steps


def certify(record,bundle,config,output,cut=79):
    root=Path(output)
    if root.exists():raise ValueError('Use a new certificate directory')
    root.mkdir(parents=True);r=json.loads(Path(record).read_text());c=copy.deepcopy(config)
    env=ParkingEnv(c);rear=FrozenRear(bundle,c);steps=[];result={}
    try:
        obs,info=env.reset(seed=r['seed'],options=r['options'])
        if env.initial_state!=r['initial']:raise ValueError('Source initial state differs')
        for row in r['steps'][:cut+1]:
            obs,reward,t,u,info=env.step(row['action'])
            steps.append(dict(action=row['action'],state=info['state'],time=info['elapsed'],reward=reward,terms=info['reward_terms']))
            if t or u:raise ValueError('Approach ended before handoff')
        for _ in range(24):
            obs,reward,t,u,info=env.step([0.,0.])
            steps.append(dict(action=[0.,0.],state=info['state'],time=info['elapsed'],reward=reward,terms=info['reward_terms']))
            if t or u:raise ValueError('Approach braking failed')
            if abs(env.state.speed)<=.003 and abs(env.state.steer)<=.015:break
        else:raise ValueError('Could not settle for handoff')
        handoff=env.state.to_dict();local=relative_pose(obs).tolist();target_id=info['target_id']
        bank=dict(target_id=target_id,local_pose=local,position_tolerance_m=.04,yaw_tolerance_rad=math.radians(.75),
            stop_speed_mps=.01,steer_tolerance_rad=.03,stop_hold_s=.5,max_age_s=.5,
            max_position_sigma_m=.10,max_yaw_sigma_rad=.03,rear_identity=rear.identity,
            evidence='Empirical finite grid, not a guaranteed safe region',certificate=None)
        gate=HandoffGate(bank,env.c)
        gate.update(obs,target_id,env.sim['dt'])
        obs,reward,t,u,info=env.step([0.,0.])
        steps.append(dict(action=[0.,0.],state=info['state'],time=info['elapsed'],reward=reward,terms=info['reward_terms']))
        if t or u or not gate.update(obs,target_id,env.sim['dt']):raise ValueError('Actual handoff failed the measured-state stop-hold gate')
        _,_,end,tail=suffix(env,obs,rear);steps.extend(tail)
        connected=dict(reason=end['reason'],elapsed=end['elapsed'],line_crossings=end['line_crossings'],
            position_error=end['position_error'],angle_error=end['angle_error'],gear_switches=end['gear_switches'])
        write_json(root/'connected_trajectory.json',dict(format=1,config=c,seed=r['seed'],options=r['options'],initial=r['initial'],steps=steps))
        cases=[];index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==target_id)
        # Full Cartesian product, including corners and both allowed gears.
        for dx in [-.04,0.,.04]:
            for dy in [-.04,0.,.04]:
                for da in [-bank['yaw_tolerance_rad'],0.,bank['yaw_tolerance_rad']]:
                    for gear in [-1,1]:
                        offset=rotation(env.goal[2])@np.array([dx,dy])
                        state=dict(handoff,x=handoff['x']+offset[0],y=handoff['y']+offset[1],yaw=wrap(handoff['yaw']+da),speed=0.,steer=0.,gear=gear)
                        try:
                            obs,_=env.reset(seed=60000000+len(cases),options=dict(stage=3,bay_index=index,state=state))
                            _,_,end,_=suffix(env,obs,rear)
                            cases.append(dict(state=state,reason=end['reason'],lines=end['line_crossings']))
                        except ValueError as error:cases.append(dict(state=state,reason='invalid_start',error=str(error)))
        clean=sum(x['reason']=='success' and x.get('lines',1)==0 for x in cases)
        valid=connected['reason']=='success' and connected['line_crossings']==0 and clean==len(cases)
        bank['certificate']=dict(accepted=valid,clean_successes=clean,attempts=len(cases),connected=connected)
        write_json(root/'bank.json',bank);write_json(root/'grid.json',cases)
        result=dict(accepted=valid,cut=cut,connected=connected,grid_clean=clean,grid_attempts=len(cases),frozen_rear=rear.identity)
        write_json(root/'report.json',result);return result
    finally:env.close();rear.close()


class ApproachEnv(gym.Env):
    """Train ONLY approach; handoff runs the frozen rear controller to completion.

    Base parking reward remains unchanged. Approach potential and completion
    terms are separate, explicit options in hierarchy.approach_reward.
    """
    metadata={'render_modes':[]}
    def __init__(self,config,bank_path,bundle):
        self.config=copy.deepcopy(config);self.bank=json.loads(Path(bank_path).read_text())
        if not self.bank.get('certificate',{}).get('accepted'):raise ValueError('Handoff certificate has not passed')
        self.base=ParkingEnv(config);self.rear=FrozenRear(bundle,config)
        if self.bank['rear_identity']!=self.rear.identity:raise ValueError('Certified rear checkpoint differs')
        self.action_space=self.base.action_space
        self.observation_space=gym.spaces.Box(-1.,1.,shape=(self.base.observation_space.shape[0]+4,),dtype=np.float32)
        self.gate=HandoffGate(self.bank,self.base.c);self.finished=True
    def observation(self,obs):
        return approach_observation(obs,self.bank)
    def potential(self,obs):
        p=relative_pose(obs);d=np.asarray(self.bank['local_pose']);w=self.config['hierarchy']['approach_reward']
        return -w['position']*np.linalg.norm(p[:2]-d[:2])-w['angle']*abs(wrap(p[2]-d[2]))
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);options=dict(options or {})
        index=next(i for i,b in enumerate(self.base.config['layout']['bays']) if b['id']==self.bank['target_id'])
        options.update(stage=3,bay_index=index)
        obs,info=self.base.reset(seed=seed,options=options);self.gate.reset();self.finished=False;self.previous=self.potential(obs)
        self.switched=False;self.elapsed=0.;return self.observation(obs),dict(info,phase='approach')
    def step(self,action):
        if self.finished:raise RuntimeError('Episode ended; reset required')
        old_steps=self.base.steps
        obs,base_reward,t,u,info=self.base.step(action);p=self.potential(obs);progress=p-self.previous;self.previous=p
        reward=base_reward+progress;handoff_reward=0.;tail_reward=0.;self.elapsed=self.base.elapsed
        ready=not (t or u) and self.gate.update(obs,info['target_id'],self.base.sim['dt'])
        if ready:
            self.switched=True
            obs,tail_reward,info,_=suffix(self.base,obs,self.rear)
            # The transition reward is credited only after the frozen suffix has succeeded.
            if info['reason']=='success' and info['line_crossings']==0:handoff_reward=self.config['hierarchy']['approach_reward']['completed_handoff']
            reward+=tail_reward+handoff_reward;t=self.base.done and info['reason']!='timeout';u=info['reason']=='timeout'
        elif not(t or u) and self.elapsed>=self.config['hierarchy']['approach_timeout_s']:
            u=True;info=dict(info,reason='approach_timeout')
        if not self.switched and info['reason']=='success':
            reward-=info['reward_terms']['success']+info['reward_terms'].get('centered_success',0.)
            info=dict(info,reason='bypassed_handoff')
        self.finished=t or u
        info=dict(info,phase='rear' if self.switched else 'approach',handoff=self.switched,
            physical_steps=self.base.steps-old_steps,
            approach_progress=float(progress),base_reward=float(base_reward),rear_reward=float(tail_reward),handoff_reward=float(handoff_reward),is_success=info['reason']=='success' and self.switched)
        return self.observation(obs),float(reward),bool(t),bool(u),info
    def close(self):self.base.close();self.rear.close()


def bootstrap_approach(config,bank,bundle,record,output,epochs=1200):
    """Pilot imitation from ONE measured successful approach, not a success claim."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    root=Path(output)
    if root.exists():raise ValueError('Use a new bootstrap directory')
    root.mkdir(parents=True);torch.set_num_threads(config['training']['threads'])
    env=ApproachEnv(config,bank,bundle);r=json.loads(Path(record).read_text())
    observations=[];actions=[];obs,info=env.reset(seed=r['seed'],options=r['options'])
    try:
        for row in r['steps']:
            observations.append(obs.copy());actions.append(row['action'])
            obs,_,t,u,info=env.step(row['action'])
            if t or u:break
        if not info['handoff'] or not info['is_success'] or info['line_crossings']:
            raise ValueError('Teacher did not physically connect to frozen rear success')
    finally:env.close()
    samples=np.asarray(observations,np.float32);targets=np.asarray(actions,np.float32)
    np.savez_compressed(root/'demonstrations.npz',observations=samples,actions=targets)
    base=DummyVecEnv([lambda:ApproachEnv(config,bank,bundle)]);cfg=config['training']
    norm=VecNormalize(base,norm_reward=False,gamma=cfg['gamma']);norm.obs_rms.update(samples)
    model=PPO('MlpPolicy',norm,device=cfg['device'],seed=cfg['seed'],policy_kwargs=dict(net_arch=cfg['net_arch']),
        **{k:cfg[k] for k in ('learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef')})
    x=torch.as_tensor(norm.normalize_obs(samples),device=model.device);y=torch.as_tensor(targets,device=model.device)
    optimizer=torch.optim.Adam(model.policy.parameters(),lr=3e-4)
    for _ in range(epochs):
        mean=model.policy.get_distribution(x).distribution.mean
        loss=((mean-y)**2).mean();optimizer.zero_grad();loss.backward();optimizer.step()
    # Fine control around a long demonstrated maneuver benefits from bounded
    # exploration; this is explicit for the NEW approach model, not the rear.
    with torch.no_grad():model.policy.log_std.fill_(math.log(.12))
    model.save(root/'model.zip');norm.training=False;norm.save(root/'vecnormalize.pkl')
    import yaml
    (root/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    write_json(root/'metadata.json',dict(kind='approach_only_v1',preprocessing=approach_contract(config),inputs=samples.shape[1],bank_path=str(Path(bank).resolve()),bank_sha256=digest(bank),
        rear_bundle=str(Path(bundle).resolve()),rear_model_sha256=digest(Path(bundle)/'model.zip'),
        demonstrations=1,training_samples=len(samples),dev_demonstrations=0,epochs=epochs,loss=float(loss.detach().cpu()),
        warning='Single-trajectory initialization; no generalization or autonomous success established',initial_action_std=.12))
    norm.close()


def evaluate_approach(config,bank,bundle,model_path,cases,output):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    import torch
    torch.set_num_threads(config['training']['threads'])
    root=Path(model_path);meta=json.loads((root/'metadata.json').read_text())
    if meta.get('preprocessing')!=approach_contract(config) or meta['bank_sha256']!=digest(bank) or meta['rear_model_sha256']!=digest(Path(bundle)/'model.zip'):
        raise ValueError('Evaluation hierarchy differs')
    model=PPO.load(root/'model.zip',device='cpu');model.policy.set_training_mode(False)
    base=DummyVecEnv([lambda:ApproachEnv(config,bank,bundle)])
    norm=VecNormalize.load(root/'vecnormalize.pkl',base);norm.training=False;norm.norm_reward=False
    env=ApproachEnv(config,bank,bundle);rows=[]
    try:
        for case in cases:
            obs,info=env.reset(seed=case['seed'],options=case.get('options'));total=0.
            while not env.finished:
                action,_=model.predict(norm.normalize_obs(obs.copy()),deterministic=True)
                obs,reward,t,u,info=env.step(action);total+=reward
            rows.append(dict(name=case['name'],reason=info['reason'],handoff=info['handoff'],success=info['is_success'],
                elapsed=info['elapsed'],reward=total,line_crossings=info['line_crossings'],position_error=info['position_error']))
        report=dict(attempts=len(rows),handoffs=sum(r['handoff'] for r in rows),successes=sum(r['success'] for r in rows),episodes=rows)
        write_json(output,report);return report
    finally:env.close();norm.close()


def train_approach(config,bank,bundle,output,steps=4096,resume=None,callback=None):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    from stable_baselines3.common.callbacks import CheckpointCallback,BaseCallback
    from stable_baselines3.common.logger import configure
    root=Path(output)
    if root.exists():raise ValueError('Use a new training directory')
    root.mkdir(parents=True);cfg=config['training'];torch.set_num_threads(cfg['threads'])
    base=DummyVecEnv([lambda:Monitor(ApproachEnv(config,bank,bundle),str(root/'episodes.monitor.csv'),info_keywords=('handoff','is_success','reason'))])
    norm=VecNormalize.load(Path(resume)/'vecnormalize.pkl',base) if resume else VecNormalize(base,norm_reward=False,gamma=cfg['gamma'])
    norm.training=True;norm.norm_reward=False
    if resume:
        meta=json.loads((Path(resume)/'metadata.json').read_text())
        if meta.get('preprocessing')!=approach_contract(config) or meta['bank_sha256']!=digest(bank) or meta['rear_model_sha256']!=digest(Path(bundle)/'model.zip'):raise ValueError('Resume hierarchy differs')
        model=PPO.load(Path(resume)/'model.zip',env=norm,device=cfg['device'])
    else:model=PPO('MlpPolicy',norm,device=cfg['device'],seed=cfg['seed'],policy_kwargs=dict(net_arch=cfg['net_arch']),
        **{k:cfg[k] for k in ('learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef')})
    model.set_logger(configure(str(root),['csv','tensorboard']))
    begin=time.perf_counter();initial=model.num_timesteps
    class Cost(BaseCallback):
        physical_steps=0
        peak_rss_mib=0.
        def _on_step(self):
            import psutil
            self.physical_steps+=sum(i['physical_steps'] for i in self.locals['infos'])
            self.peak_rss_mib=max(self.peak_rss_mib,psutil.Process().memory_info().rss/2**20)
            return True
    cost=Cost()
    try:
        callbacks=[cost,CheckpointCallback(1024,str(root/'checkpoints'),save_vecnormalize=True)]
        if callback is not None:callbacks.append(callback)
        model.learn(total_timesteps=steps,reset_num_timesteps=not bool(resume),callback=callbacks)
    finally:
        model.save(root/'model.zip');norm.save(root/'vecnormalize.pkl')
        import yaml
        (root/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
        write_json(root/'metadata.json',dict(kind='approach_only_v1',preprocessing=approach_contract(config),inputs=norm.observation_space.shape[0],
            appended_features=['handoff_x/12','handoff_y/12','sin_handoff_yaw','cos_handoff_yaw'],bank_path=str(Path(bank).resolve()),bank_sha256=digest(bank),
            rear_bundle=str(Path(bundle).resolve()),rear_model_sha256=digest(Path(bundle)/'model.zip'),normalization='training only; freeze at evaluation'))
        write_json(root/'benchmark.json',dict(environment_steps=model.num_timesteps-initial,wall_seconds=time.perf_counter()-begin,timesteps=model.num_timesteps,
            approach_decisions=model.num_timesteps-initial,physical_steps=cost.physical_steps,peak_sampled_rss_mib=cost.peak_rss_mib,
            note='One approach step may include the complete frozen rear rollout; no updates to the rear model'))
        norm.close()


def continuous(config,bank,bundle,initial,cases,output,logdir,steps=4096):
    import os
    import fcntl
    from collections import deque
    from torch.utils.tensorboard import SummaryWriter
    from stable_baselines3.common.callbacks import BaseCallback
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'.controller.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise ValueError('Hierarchy controller already running')
    if (root/'status.json').exists():raise ValueError('Use a new controller directory and resume from a saved round')
    logroot=Path(logdir);logroot.mkdir(parents=True,exist_ok=True)
    loglock=(logroot/'.writer.lock').open('a+')
    try:fcntl.flock(loglock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise ValueError('Hierarchy dashboard already has a writer')
    if list(logroot.rglob('events.out.tfevents.*')):raise ValueError('Preserve dashboard events: use a new logdir when resuming')
    train_writer=SummaryWriter(str(logroot/'train'));eval_writer=SummaryWriter(str(logroot/'eval'))
    window=deque(maxlen=50);eval_window=deque(maxlen=50);current=initial;number=0
    def status(phase,**extra):write_json(root/'status.json',dict(phase=phase,pid=os.getpid(),round=number,resume=str(current),**extra))
    class Episodes(BaseCallback):
        def _on_step(self):
            for info in self.locals['infos']:
                if 'episode' in info:
                    window.append(float(info['episode']['r']))
                    train_writer.add_scalar('reward_avg',sum(window)/len(window),self.num_timesteps);train_writer.flush()
            return not (root/'STOP').exists()
    try:
        while not (root/'STOP').exists():
            number+=1;run=root/f'round_{number:03d}';c=copy.deepcopy(config);c['training']['seed']+=number*101
            status('training',active_run=str(run))
            train_approach(c,bank,bundle,run,steps,current,Episodes());current=run
            if (root/'STOP').exists():break
            status('validating',active_run=str(run))
            result=evaluate_approach(config,bank,bundle,current,cases,run/'evaluation.json')
            for row in result['episodes']:eval_window.append(row['reward'])
            benchmark=json.loads((run/'benchmark.json').read_text())
            eval_writer.add_scalar('reward_avg',sum(eval_window)/len(eval_window),benchmark['timesteps']);eval_writer.flush()
            status('round_complete',evaluation=result,benchmark=benchmark)
        status('stopped')
    except Exception as error:
        status('failed',error=str(error));raise
    finally:train_writer.close();eval_writer.close();loglock.close();lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('certify');c.add_argument('--record',required=True);c.add_argument('--cut',type=int,default=79)
    t=sub.add_parser('train');t.add_argument('--bank',required=True);t.add_argument('--steps',type=int,default=4096);t.add_argument('--resume')
    b=sub.add_parser('bootstrap');b.add_argument('--bank',required=True);b.add_argument('--record',required=True);b.add_argument('--epochs',type=int,default=1200)
    ev=sub.add_parser('evaluate');ev.add_argument('--bank',required=True);ev.add_argument('--model',required=True);ev.add_argument('--cases',required=True)
    co=sub.add_parser('continuous');co.add_argument('--bank',required=True);co.add_argument('--resume',required=True);co.add_argument('--cases',required=True);co.add_argument('--logdir',required=True);co.add_argument('--steps',type=int,default=4096)
    for q in [c,t,b,ev,co]:
        q.add_argument('--config',required=True);q.add_argument('--rear-model',required=True);q.add_argument('--output',required=True)
    args=p.parse_args();cfg=load_config(args.config)
    if args.command=='certify':print(json.dumps(certify(args.record,args.rear_model,cfg,args.output,args.cut),indent=2))
    elif args.command=='bootstrap':bootstrap_approach(cfg,args.bank,args.rear_model,args.record,args.output,args.epochs)
    elif args.command=='evaluate':print(json.dumps(evaluate_approach(cfg,args.bank,args.rear_model,args.model,json.loads(Path(args.cases).read_text())['cases'],args.output),indent=2))
    elif args.command=='continuous':continuous(cfg,args.bank,args.rear_model,args.resume,json.loads(Path(args.cases).read_text())['cases'],args.output,args.logdir,args.steps)
    else:train_approach(cfg,args.bank,args.rear_model,args.output,args.steps,args.resume)


if __name__=='__main__':main()
