"""Planned parallel-parking stages with a bounded learned residual controller.

The map path and its direction sequence are explicit runtime inputs. Successful
zero-residual driving is a controller baseline, NOT learned parking success.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import gymnasium as gym
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .geometry import rotation,wrap
from .providers import observation_contract
from .parallel_planner import PlannedParallelReference
from .aisle_starts import apply_start_profile
from .far_scenarios import generate
from .learning import write_json,summarize,fixed_cases

FEATURES=['waypoint_x/12','waypoint_y/12','sin_waypoint_yaw','cos_waypoint_yaw','remaining/12','cross_track/3',
          'curvature/max','planned_direction','phase_steer','phase_drive','phase_brake','phase_done','reference_steer','reference_speed','segment_fraction']


def contract(config):
    path=Path(config['path_tracking']['plan'])
    schema,names=observation_contract(config)
    front=config['path_tracking'].get('kind')=='front_handoff'
    result=dict(schema='front_path_handoff_residual_v1' if front else 'parallel_path_residual_v1',base=dict(schema=schema,names=names),vehicle=config['vehicle'],decision_dt=config['simulation']['dt'],features=FEATURES+(['rear_policy_active'] if front else []),
        plan_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),steer_residual_rad=config['path_tracking']['max_steer_residual_rad'],
        speed_residual_mps=config['path_tracking']['max_speed_residual_mps'])
    if front:
        h=config['front_handoff'];result.update(bank_sha256=hashlib.sha256(Path(h['bank']).read_bytes()).hexdigest(),
            rear_model_sha256=hashlib.sha256((Path(h['rear_model'])/'model.zip').read_bytes()).hexdigest(),
            start_coverage=h['start_variation'],start_reference=h['start_reference'])
    if config['path_tracking'].get('min_creep_guard',False):result['minimum_creep_guard']=True
    return result


def make_env(config):
    if config['path_tracking'].get('kind')=='front_handoff':
        from .front_tracking import FrontTrackingEnv
        return FrontTrackingEnv(config)
    return TrackingEnv(config)


def build(source,output):
    root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve experiments: use a new output directory')
    c=load_config(source);apply_start_profile(c,c['auto_training']['profiles'][2]);c.pop('auto_training')
    c['simulation'].update(stage=3,start_mode='aisle',parallel_start_outside=True,parallel_curriculum_band=None,horizon=180.)
    c['training'].update(seed=4301,curriculum=False,net_arch=[64,64],activation='tanh')
    c['training'].pop('stop_file',None);c['training'].pop('resume_timestep_floor',None)
    root.mkdir(parents=True);asset=Path(c['bootstrap']['parallel_plan']);(root/'reference_plan.json').write_bytes(asset.read_bytes())
    c['path_tracking']=dict(plan=str(root/'reference_plan.json'),max_steer_residual_rad=.005,max_speed_residual_mps=.03,
        initial_policy_std=.2,path_distance_weight=2.,cross_track_weight=4.,path_angle_weight=1.,segment_bonus=.5,residual_penalty=.01,
        prefix_feedback=False,scope='Three mapped synthetic parallel bays, fixed known path, narrow lateral start band; not MORAI or arbitrary-layout planning')
    c['bootstrap']['parallel_plan']=c['path_tracking']['plan']
    c['auto_training']=dict(profiles=[dict(name='planned_parallel_three_bays',validation=str(root/'validation.json'))],
        validation_seed_base=97000000,validation_gears=[-1,1],validation_repeats_by_style=dict(parallel=2))
    generate(c);c.pop('auto_training')
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False));return c


def canonical_pose(obs,side):
    difference=math.atan2(float(obs[2]),float(obs[3]));xy=-(np.asarray(obs[:2],float)*12.)@rotation(difference)
    return np.array([xy[0],xy[1]*side,-difference*side])


def path_errors(pose,item):
    endpoint=np.asarray(item['pose']);k=item['curvature'];direction=item['direction']
    if abs(k)>1e-9:
        remaining=wrap(endpoint[2]-pose[2])/k*direction
        center=endpoint[:2]+np.array([-math.sin(endpoint[2]),math.cos(endpoint[2])])/k
        cross=math.copysign(1.,k)*(1/abs(k)-np.linalg.norm(pose[:2]-center))
    else:
        axis=np.array([math.cos(endpoint[2]),math.sin(endpoint[2])]);diff=pose[:2]-endpoint[:2]
        remaining=-float(diff@axis)*direction;cross=float(diff@np.array([-axis[1],axis[0]]))
    return float(remaining),float(cross),wrap(endpoint[2]-pose[2])


class TrackingEnv(gym.Env):
    metadata={'render_modes':[]}
    def __init__(self,config):
        self.config=copy.deepcopy(config);self.base=ParkingEnv(config);self.c=self.base.c;self.p=config['path_tracking']
        if config['perception']['source']!='truth':raise ValueError('Cached-path reward and coverage require a separate perception validation before noisy/tracked use')
        self.plan=json.loads(Path(self.p['plan']).read_text())
        if self.c.get('longitudinal_model','first_order')!='first_order':raise ValueError('This reference stopping law requires separately validated first-order dynamics')
        if self.plan.get('vehicle_config',self.c)!=self.c:raise ValueError('Path vehicle model differs')
        self.action_space=gym.spaces.Box(-1.,1.,shape=(2,),dtype=np.float32)
        self.observation_space=gym.spaces.Box(-1.,1.,shape=(self.base.observation_space.shape[0]+len(FEATURES),),dtype=np.float32)
        self.finished=True
    def prepare(self,obs):
        if obs[25]>.5:self.reference=self.controller.predict(obs)[0]
        else:self.reference=np.array([obs[7],0.],np.float32)
        self.item=copy.deepcopy(self.controller.segments[min(self.controller.index,len(self.controller.segments)-1)])
        self.phase=self.controller.phase if self.controller.index<len(self.controller.segments) else 'done'
        self.raw=obs
    def observation(self):
        pose=canonical_pose(self.raw,self.side);target=np.asarray(self.item['pose']);local=(target[:2]-pose[:2])@rotation(pose[2])
        remaining,cross,angle=path_errors(pose,self.item);maximum=math.tan(self.c['max_steer'])/self.c['wheelbase']
        features=[local[0]/12,local[1]/12,math.sin(angle),math.cos(angle),remaining/12,cross/3,self.item['curvature']/maximum,self.item['direction'],
            *[float(self.phase==p) for p in ['steer','drive','brake','done']],*self.reference,self.controller.index/len(self.controller.segments)]
        return np.r_[self.raw,np.clip(features,-1,1)].astype(np.float32)
    def potential(self,obs,item):
        pose=canonical_pose(obs,self.side);_,cross,angle=path_errors(pose,item)
        return (-self.p['path_distance_weight']*np.linalg.norm(pose[:2]-np.asarray(item['pose'][:2]))
            -self.p['cross_track_weight']*abs(cross)-self.p['path_angle_weight']*abs(angle))
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);raw,info=self.base.reset(seed=seed,options=options)
        if self.base.bay.get('parking_style')!='parallel':raise ValueError('Tracking requires a parallel target')
        self.side=self.base.bay['road_side'];self.controller=PlannedParallelReference(self.c,self.plan,side=self.side,
            decision_dt=self.base.sim['dt'],prefix_feedback=self.p.get('prefix_feedback',False))
        self.finished=False;self.visited={0};self.prepare(raw)
        return self.observation(),dict(info,tracking_phase=self.phase,segment_index=self.controller.index)
    def step(self,action):
        if self.finished:raise RuntimeError('Episode ended; reset required')
        residual=np.asarray(action,float)
        if residual.shape!=(2,) or not np.isfinite(residual).all():raise ValueError('Finite residual action shape (2,) required')
        residual=np.clip(residual,-1,1);actual=self.reference.astype(float).copy();used_phase=self.phase;used_index=self.controller.index
        # Direction and stop/steer transitions belong to the path state machine.
        active=self.phase=='drive' and abs(actual[1]*self.c['max_speed'])>.01 and self.raw[25]>.5
        if active:
            actual[0]+=self.side*self.p['max_steer_residual_rad']*residual[0]/self.c['max_steer']
            direction=self.item['direction'];remaining,_,_=path_errors(canonical_pose(self.raw,self.side),self.item)
            stopping=max(0.,self.raw[6]*self.c['max_speed']*direction)/self.c['speed_gain']
            safe=max(abs(actual[1]*self.c['max_speed']),(remaining-stopping)/self.base.sim['dt'])
            magnitude=abs(actual[1]*self.c['max_speed'])+self.p['max_speed_residual_mps']*residual[1]
            if self.p.get('min_creep_guard',False):
                floor=min(abs(actual[1]*self.c['max_speed']),self.c.get('speed_deadband_mps',0.)+1e-5)
                magnitude=max(floor,magnitude)
            actual[1]=direction*max(0.,min(safe,magnitude,self.c['max_speed']))/self.c['max_speed']
        actual=np.clip(actual,-1,1).astype(np.float32)
        before=self.potential(self.raw,self.item);item=self.item
        raw,base_reward,t,u,info=self.base.step(actual);progress=self.potential(raw,item)-before
        self.prepare(raw);bonus=0.
        if self.controller.index not in self.visited:
            self.visited.add(self.controller.index);bonus=self.p['segment_bonus']
        penalty=-self.p['residual_penalty']*float(np.sum(residual**2)) if active else 0.
        terms=dict(info['reward_terms'],path_progress=float(progress),path_segment=float(bonus),residual=float(penalty))
        self.finished=t or u
        info=dict(info,reward_terms=terms,tracking_phase=used_phase,next_tracking_phase=self.phase,segment_index=used_index,
            next_segment_index=self.controller.index,issued_action=actual.astype(np.float32).tolist(),residual_action=residual.tolist())
        return self.observation(),float(base_reward+progress+bonus+penalty),t,u,info
    def close(self):self.base.close()


def evaluate(config,cases,output,model=None,norm=None,record=None):
    e=make_env(config);rows=[]
    try:
        for case in cases:
            obs,info=e.reset(seed=case['seed'],options=case['options']|dict(stage=3));total=0.;steps=[]
            while not e.finished:
                action=np.zeros(2,np.float32) if model is None else model.predict(norm.normalize_obs(obs.copy()) if norm else obs,deterministic=True)[0]
                obs,reward,t,u,info=e.step(action);total+=reward
                steps.append(dict(action=info['issued_action'],residual_action=info['residual_action'],state=info['state'],time=info['elapsed'],reward=sum(v for k,v in info['reward_terms'].items() if not k.startswith('path_') and k not in ('residual','connection_success')),
                    terms={k:v for k,v in info['reward_terms'].items() if not k.startswith('path_') and k not in ('residual','connection_success')},tracking_phase=info['tracking_phase'],segment_index=info['segment_index']))
            rows.append(dict(case=case['name'],stage=3,seed=case['seed'],target_id=info['target_id'],parking_style=info['parking_style'],region_id=info['region_id'],reward=total,
                **{k:info[k] for k in ['reason','position_error','angle_error','elapsed','gear_switches','line_contact_seconds','line_crossings','center_error_m']},
                **{k:info[k] for k in ['handed_off','handoff_time'] if k in info}))
            if record:
                write_json(Path(record)/(case['name']+'.json'),dict(format=1,config=config,seed=case['seed'],options=case['options']|dict(stage=3),initial=e.base.initial_state,steps=steps,
                    controller='path reference plus residual; action is actual issued command, reward is base parking reward for exact replay'))
        result=dict(scope='Planned path plus bounded residual; zero policy baseline is not learned parking',preprocessing=contract(config),
            case_identity=[dict(name=c['name'],seed=c['seed']) for c in cases],aggregate=summarize(rows),stages={'3':summarize(rows)},episodes=rows)
        write_json(output,result);return result
    finally:e.close()


def save_policy(model,norm,config,path):
    path=Path(path);path.mkdir(parents=True,exist_ok=True);model.save(path/'model.zip');norm.save(path/'vecnormalize.pkl')
    (path/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    write_json(path/'metadata.json',dict(kind='front_path_handoff_residual' if config['path_tracking'].get('kind')=='front_handoff' else 'planned_parallel_residual',timesteps=model.num_timesteps,
        preprocessing=contract(config),inputs=norm.observation_space.shape[0],model_sha256=hashlib.sha256((path/'model.zip').read_bytes()).hexdigest()))


def load_policy(path,config):
    import torch
    torch.set_num_threads(config['training']['threads'])
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    path=Path(path);meta=json.loads((path/'metadata.json').read_text())
    if meta['preprocessing']!=contract(config):raise ValueError('Path, residual actions, or observation schema changed')
    if meta['model_sha256']!=hashlib.sha256((path/'model.zip').read_bytes()).hexdigest():raise ValueError('Checkpoint hash differs')
    model=PPO.load(path/'model.zip',device='cpu');model.policy.set_training_mode(False)
    norm=VecNormalize.load(path/'vecnormalize.pkl',DummyVecEnv([lambda:make_env(config)]));norm.training=False;norm.norm_reward=False
    return model,norm


def train(config,output,steps,resume=None,stop=None,timestep_floor=0):
    import csv,time,torch,psutil
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from .learning import TimedPPO
    root=Path(output)
    if root.exists():raise ValueError('Use a new training round')
    root.mkdir(parents=True);c=copy.deepcopy(config);cfg=c['training'];torch.set_num_threads(cfg['threads'])
    base=DummyVecEnv([lambda:Monitor(make_env(c),str(root/'episodes.csv'))]);base.seed(cfg['seed'])
    if resume:
        old,check=load_policy(resume,c);check.close();del old
        norm=VecNormalize.load(Path(resume)/'vecnormalize.pkl',base)
        model=TimedPPO.load(Path(resume)/'model.zip',env=norm,device=cfg['device'])
    else:
        norm=VecNormalize(base,norm_reward=False,gamma=cfg['gamma'])
        model=TimedPPO('MlpPolicy',norm,device=cfg['device'],seed=cfg['seed'],
            **{k:cfg[k] for k in ['learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef']},
            policy_kwargs=dict(net_arch=cfg['net_arch'],activation_fn={'tanh':torch.nn.Tanh,'relu':torch.nn.ReLU}[cfg.get('activation','tanh')]),target_kl=cfg.get('target_kl'))
        with torch.no_grad():
            model.policy.action_net.weight.zero_();model.policy.action_net.bias.zero_();model.policy.log_std.fill_(math.log(c['path_tracking']['initial_policy_std']))
    model.num_timesteps=max(model.num_timesteps,timestep_floor)
    norm.training=True;norm.norm_reward=False;model.update_seconds=[];model.set_logger(configure(str(root),['csv','tensorboard']))
    save_policy(model,norm,c,root/'initial');initial=model.num_timesteps;begin=time.perf_counter()
    stream=(root/'reward_terms.csv').open('w',newline='');starts=(root/'start_states.jsonl').open('w')
    class Log(BaseCallback):
        writer=None;peak=0.
        def _on_step(self):
            self.peak=max(self.peak,psutil.Process().memory_info().rss/2**20)
            for info in self.locals['infos']:
                state=info['state'];action=info['issued_action']
                row=dict(step=self.num_timesteps,**info['reward_terms'],reason=info['reason'],actual_speed=state['speed'],actual_steer=state['steer'],actual_gear=state['gear'],
                    actual_x=state['x'],actual_y=state['y'],actual_yaw=state['yaw'],elapsed=info['elapsed'],gear_switches=info['gear_switches'],
                    action_steer=action[0],action_speed=action[1],start_kind=info['start_kind'],target_id=info['target_id'],
                    tracking_phase=info['tracking_phase'],segment_index=info['segment_index'])
                if self.writer is None:self.writer=csv.DictWriter(stream,fieldnames=list(row));self.writer.writeheader()
                self.writer.writerow(row);stream.flush()
                if info['episode_step']==1:
                    starts.write(json.dumps(dict(step=self.num_timesteps,start_kind=info['start_kind'],target_id=info['target_id'],state=info['initial_state'],goal=info['goal']))+'\n');starts.flush()
                for name,value in info['reward_terms'].items():self.logger.record_mean('reward/'+name,value)
            return stop is None or not Path(stop).exists()
    callback=Log()
    try:
        model.learn(total_timesteps=steps,reset_num_timesteps=not bool(resume),callback=callback)
        save_policy(model,norm,c,root/'final')
        write_json(root/'benchmark.json',dict(environment_steps=model.num_timesteps-initial,initial_timesteps=initial,final_timesteps=model.num_timesteps,
            wall_seconds=time.perf_counter()-begin,total_update_seconds=sum(model.update_seconds),peak_sampled_rss_mib=callback.peak,
            scope='Actual residual-policy learning; known path controller remains active'))
    finally:stream.close();starts.close();norm.close()


def continuous(config,output,cases,steps=4096,resume=None,baseline_report=None):
    import os,fcntl
    from .auto_train import atomic_json
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'.controller.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise ValueError('Tracking controller already active')
    if (root/'auto_status.json').exists():raise ValueError('Use a new controller directory')
    (root/'controller_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False));number=0;current=resume;best=resume;best_metrics=None;clock=0;bad=0
    def status(phase,**extra):atomic_json(root/'auto_status.json',dict(phase=phase,pid=os.getpid(),round=number,profile_name='front_path_handoff_residual' if config['path_tracking'].get('kind')=='front_handoff' else 'parallel_planned_residual',resume=current,**extra))
    try:
        status('validating_baseline')
        if baseline_report is not None:
            baseline=json.loads(Path(baseline_report).read_text())
            if baseline.get('preprocessing')!=contract(config) or baseline.get('case_identity')!=[dict(name=c['name'],seed=c['seed']) for c in cases]:
                raise ValueError('Baseline path/config/cases differ')
            write_json(root/'baseline_profile_0.json',baseline)
        elif resume:
            model,norm=load_policy(resume,config)
            try:baseline=evaluate(config,cases,root/'baseline_profile_0.json',model,norm)
            finally:norm.close()
        else:baseline=evaluate(config,cases,root/'baseline_profile_0.json')
        m=baseline['aggregate'];best_metrics=(m['clean_success_rate'],-m['mean_line_contact_seconds'],-m['mean_elapsed'])
        if best is None:best=str(root/'round_001/initial')
        while not (root/'STOP').exists():
            number+=1;run=root/f'round_{number:03d}';c=copy.deepcopy(config);c['training']['seed']+=number*101
            status('training',active_run=str(run),active_round=number);atomic_json(root/'latest_run.json',dict(run=str(run),round=number))
            train(c,run,steps,current,root/'STOP',clock);current=str(run/'final')
            clock=json.loads((run/'final/metadata.json').read_text())['timesteps']
            if (root/'STOP').exists():break
            status('validating',active_run=str(run));model,norm=load_policy(current,config)
            try:result=evaluate(config,cases,run/'auto_validation.json',model,norm)
            finally:norm.close()
            metrics=result['aggregate'];key=(metrics['clean_success_rate'],-metrics['mean_line_contact_seconds'],-metrics['mean_elapsed'])
            if key>best_metrics:best=current;best_metrics=key;bad=0
            elif key[0]<best_metrics[0]-.2:bad+=1
            else:bad=0
            atomic_json(root/'best.json',dict(model=best,selection=best_metrics,scope='Combined path-controller plus learned residual, not standalone learned parking'))
            if bad>=3:
                write_json(run/'rollback.json',dict(resume=best,timestep_floor=clock,reason='Three measured clean-success regressions'))
                current=best;bad=0
            if config['path_tracking'].get('selection_strategy')=='best':current=best
            status('round_complete',active_run=str(run),evaluation=metrics,best=best)
        status('stopped')
    except Exception as error:status('failed',error=str(error));raise
    finally:lock.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build');b.add_argument('--source',required=True);b.add_argument('--output',required=True)
    e=sub.add_parser('baseline');e.add_argument('--config',required=True);e.add_argument('--cases',required=True);e.add_argument('--output',required=True);e.add_argument('--record')
    t=sub.add_parser('train');t.add_argument('--config',required=True);t.add_argument('--cases',required=True);t.add_argument('--output',required=True);t.add_argument('--steps',type=int,default=4096);t.add_argument('--resume');t.add_argument('--baseline-report')
    ev=sub.add_parser('evaluate');ev.add_argument('--config',required=True);ev.add_argument('--cases',required=True);ev.add_argument('--output',required=True);ev.add_argument('--record');ev.add_argument('--model',required=True)
    a=p.parse_args()
    if a.command=='build':build(a.source,a.output);print('Built explicit planned-path residual experiment')
    elif a.command=='train':continuous(load_config(a.config),a.output,fixed_cases(a.cases),a.steps,a.resume,a.baseline_report)
    elif a.command=='evaluate':
        c=load_config(a.config);model,norm=load_policy(a.model,c)
        try:print(json.dumps(evaluate(c,fixed_cases(a.cases),a.output,model,norm,a.record)['aggregate'],indent=2))
        finally:norm.close()
    else:print(json.dumps(evaluate(load_config(a.config),fixed_cases(a.cases),a.output,record=a.record)['aggregate'],indent=2))


if __name__=='__main__':main()
