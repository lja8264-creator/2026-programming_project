"""Offline successful demonstrations for local PPO recovery; never a live driver."""
import argparse
import copy
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .env import load_config
from .learning import load_policy, save_bundle, write_json
from .parallel_planner import ParallelPlanner
from .parking_recovery import simple_plans
from .response_reference import ResponseReference
from .stall_recovery import RecoveryEnv, key, assess
from stable_baselines3.common.running_mean_std import RunningMeanStd


def replay(env, options, plan, seed):
    obs, info = env.reset(options=options, seed=seed)
    teacher = ResponseReference(env.c, plan, speed=.2, decision_dt=env.sim['dt'],
        feedback=dict(stop_hold_s=0., heading_gain=1.2, cross_track_gain=.8, progress_mode='position'))
    rng = np.random.default_rng(seed)
    observations, actions, rewards, states = [], [], [], []
    for _ in range(math.ceil(env.sim['horizon']/env.sim['dt'])+2):
        action, _ = teacher.predict(obs)
        if env.sim.get('action_speed_scale') == 'command_cap':
            action[1] *= env.c['max_speed']/env.command_speed_cap()
        if abs(action[1]) > .03:
            action += rng.normal(0., [.012, .008], 2).astype(np.float32)
        action = np.clip(action,-1.,1.).astype(np.float32)
        observations.append(obs.copy()); actions.append(action.copy())
        obs, reward, term, trunc, info = env.step(action)
        rewards.append(reward); states.append(info['state'])
        if term or trunc:
            break
    return info, observations, actions, rewards, states


def collect_one(config, row, number, split, output):
    env = RecoveryEnv(config)
    attempts = []
    try:
        env.reset(options=row)
        planner = ParallelPlanner(env,paint_mode='penalize')
        # Same explicit map-region-veto-off profile as the current execution.
        # Physical collision and numeric world bounds remain enforced in replay.
        planner.drivable = None; planner.paint_union = None
        plans = [p for p in simple_plans(planner,env.state) if p['segments'][-1]['direction']==-1]
        for plan in plans[:4]:
            info, x, y, rewards, states = replay(env,row,plan,311100+number)
            attempts.append(dict(reason=info['reason'],position_error=info['position_error'],
                                 angle_error=info['angle_error'],elapsed=info['elapsed']))
            if info['reason'] != 'success':
                continue
            path = Path(output)/f'episode_{number:03d}'
            path.mkdir()
            np.savez_compressed(path/'samples.npz',observations=np.asarray(x,np.float32),
                                actions=np.asarray(y,np.float32),rewards=np.asarray(rewards,np.float32))
            write_json(path/'trajectory.json',dict(options=row,plan=plan,
                steps=[dict(state=s,action=a.tolist(),reward=float(r)) for s,a,r in zip(states,y,rewards)]))
            return dict(number=number,split=split,accepted=True,path=str(path),options=row,attempts=attempts)
        return dict(number=number,split=split,accepted=False,options=row,attempts=attempts)
    finally:
        env.close()


def collect(experiment, output, workers=2):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    experiment=Path(experiment);config=load_config(experiment/'config.yaml')
    options=json.loads((experiment/'recorded.json').read_text())['options']
    forbidden={key(case['options']) for file in ('validation.json','held_out.json')
               for case in json.loads((experiment/file).read_text())['cases']}
    rng=np.random.default_rng(611102);jobs=[];seen=set()
    for number in range(24):
        row=copy.deepcopy(options)
        if number:
            row['state'].update(x=float(row['state']['x']+rng.uniform(-.2,.2)),
                y=float(row['state']['y']+rng.uniform(-.2,.2)),
                yaw=float(row['state']['yaw']+rng.uniform(-.05,.05)))
        row['start_kind']='offline_recovery_demonstration'
        if key(row) in forbidden or key(row) in seen:
            raise ValueError('Demonstration/evaluation overlap')
        seen.add(key(row));jobs.append((row,number,'dev' if number>=20 else 'train'))
    rows=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(collect_one,config,row,number,split,str(out)) for row,number,split in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
            report=dict(source='OFFLINE_PLANNER_PHYSICALLY_REPLAYED',ppo_success=False,
                commands_sent=False,evaluation_used_for_labels=False,episodes=sorted(rows,key=lambda r:r['number']))
            write_json(out/'dataset.json',report)
            print(f"Offline demonstrations {len(rows)}/24, accepted {sum(r['accepted'] for r in rows)}",flush=True)
    for split in ('train','dev'):
        accepted=[r for r in rows if r['accepted'] and r['split']==split]
        if not accepted:
            raise RuntimeError('No accepted '+split+' demonstrations')
        arrays=[np.load(Path(r['path'])/'samples.npz') for r in accepted]
        try:
            np.savez_compressed(out/f'{split}.npz',observations=np.concatenate([a['observations'] for a in arrays]),
                                actions=np.concatenate([a['actions'] for a in arrays]))
        finally:
            for array in arrays:array.close()
    return out


def recalibrate_norm(model,norm,observations):
    old_mean=norm.obs_rms.mean.copy();old_std=np.sqrt(norm.obs_rms.var+norm.epsilon)
    norm.obs_rms=RunningMeanStd(shape=norm.observation_space.shape)
    norm.obs_rms.update(observations)
    new_std=np.sqrt(norm.obs_rms.var+norm.epsilon)
    ratio=torch.as_tensor(new_std/old_std,dtype=torch.float32)
    shift=torch.as_tensor((norm.obs_rms.mean-old_mean)/old_std,dtype=torch.float32)
    # A formerly constant feature has no learned extrapolation outside its old
    # clipped range. Scaling such columns by thousands saturates the MLP.
    # Relearn only these newly varying columns; retain the old mean contribution.
    newly_variable=((old_std<.001)&(new_std>10.*old_std)) | (
        np.abs(norm.obs_rms.mean-old_mean)>norm.clip_obs*old_std)
    ratio[newly_variable]=0.;shift[newly_variable]=0.
    # Preserve the input affine map wherever normalization clipping is inactive.
    with torch.no_grad():
        for layer in (model.policy.mlp_extractor.policy_net[0],model.policy.mlp_extractor.value_net[0]):
            weight=layer.weight.clone();layer.bias.add_(weight@shift);layer.weight.mul_(ratio[None])
    norm.training=False
    return np.flatnonzero(newly_variable).tolist()


def fit(experiment,dataset,source,output,epochs=1000,recalibrate=False):
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    config=load_config(Path(experiment)/'config.yaml')
    model,norm=load_policy(source,config)
    try:
        data={};raw={}
        for split in ('train','dev'):
            with np.load(Path(dataset)/f'{split}.npz') as arrays:
                raw[split]=(arrays['observations'].copy(),arrays['actions'].copy())
        reset_features=[]
        if recalibrate:
            reset_features=recalibrate_norm(model,norm,raw['train'][0])
        norm.training=False
        for split,(observations,actions) in raw.items():
            data[split]=(torch.as_tensor(norm.normalize_obs(observations)),torch.as_tensor(actions))
        params=list(model.policy.mlp_extractor.policy_net.parameters())+list(model.policy.action_net.parameters())
        optimizer=torch.optim.Adam(params,lr=3e-4)
        rng=np.random.default_rng(611103);best=float('inf');best_state=None;curve=[]
        for epoch in range(epochs):
            x,y=data['train']
            for indices in np.array_split(rng.permutation(len(x)),max(1,math.ceil(len(x)/256))):
                prediction=model.policy.get_distribution(x[indices]).get_actions(deterministic=True)
                weight=1.+9.*(y[indices,1].abs()<.01).float()
                loss=(((prediction-y[indices]).square()*torch.tensor([1.,4.])).mean(1)*weight).mean()
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step()
            with torch.no_grad():
                x,y=data['dev'];prediction=model.policy.get_distribution(x).get_actions(deterministic=True)
                error=float(((prediction-y).square()*torch.tensor([1.,4.])).mean())
                if error<best:
                    best=error;best_state=copy.deepcopy(model.policy.state_dict())
            if (epoch+1)%100==0:
                curve.append(dict(epoch=epoch+1,dev_action_mse=error))
                write_json(out/'fit_progress.json',dict(curve=curve))
                print(f'Local imitation {epoch+1}/{epochs}: dev MSE {error:.6f}',flush=True)
        model.policy.load_state_dict(best_state)
        model.policy.optimizer.state.clear()
        save_bundle(model,config,out/'model',norm)
        write_json(out/'fit.json',dict(source=str(source),dataset=str(dataset),epochs=epochs,
            best_dev_mse=best,curve=curve,normalization='train-only recalibration then frozen' if recalibrate else 'original frozen',
            newly_variable_normalization_columns_reinitialized=reset_features,
            additional_environment_steps=0,supervised_warm_start=True,
            planner_at_inference=False,commands_sent=False))
    finally:
        norm.close()
    validation=json.loads((Path(experiment)/'validation.json').read_text())
    assess(out/'model',config,validation,out/'validation.json')
    row=json.loads((Path(experiment)/'recorded.json').read_text())['options']
    assess(out/'model',config,dict(cases=[dict(name='recorded_training_stall',stage=3,seed=411119,options=row)]),
           out/'recorded_diagnosis.json')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',required=True);p.add_argument('--dataset',required=True)
    p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--epochs',type=int,default=1000)
    a=p.parse_args()
    if min(a.workers,a.epochs)<1:p.error('workers/epochs must be positive')
    collect(a.experiment,a.dataset,a.workers)
    fit(a.experiment,a.dataset,a.source,a.output,a.epochs)


if __name__=='__main__':main()
