"""Clean independent demonstrations -> neural behavior cloning -> ordinary PPO.

The reference controller is used ONLY while collecting new training data. Saved
bundles contain a standard SB3 MLP, not the reference controller. Evaluation
manifests are exclusion lists, never demonstrations or supervised labels.
"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import torch
import yaml
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.running_mean_std import RunningMeanStd
from .control_probe import ReferencePolicy
from .env import ParkingEnv, load_config
from .geometry import rotation, wrap
from .learning import TimedPPO, fingerprint, load_policy, save_bundle, write_json
from .model import footprint
from .aisle_starts import apply_start_profile
from .providers import observation_contract


def profile_config(config):
    c=copy.deepcopy(config)
    profile=c['auto_training']['profiles'][c['bootstrap']['collection_profile']]
    return apply_start_profile(c,profile)


def pose_key(state):
    return tuple(round(float(state[k]),7) for k in ('x','y','yaw','speed','steer','gear'))


def exclusions(directory):
    seeds=set();poses=set();files={}
    for path in sorted(Path(directory).rglob('*.json')):
        data=json.loads(path.read_text())
        if not isinstance(data,dict) or data.get('split') not in ('validation','held_out'):continue
        files[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for case in data['cases']:
            seeds.add(case['seed'])
            if 'state' in case['options']:
                state=dict(speed=0.,steer=0.,gear=1)|case['options']['state']
                poses.add(pose_key(state))
    return seeds,poses,files


def discounted_returns(rewards,gamma):
    result=np.empty(len(rewards),np.float32);value=0.
    for i in range(len(rewards)-1,-1,-1):
        value=float(rewards[i])+gamma*value;result[i]=value
    return result


def bounded_action_errors(prediction,target):
    """One-sided boundary loss matches SB3's saturated action contract.

    At a demonstrated +1, predictions above +1 yield the same actual command;
    wrong-side predictions still receive gradients back toward the target.
    """
    return torch.where(target>=.999,torch.relu(1.-prediction)**2,
                       torch.where(target<=-.999,torch.relu(1.+prediction)**2,(prediction-target)**2))


def stationary_hold_mask(observations,actions,episode_ids,vehicle):
    """Exclude redundant expert dwell labels, retain motion and final stops.

    The complete actual commands/rewards stay in the dataset and critic loss.
    Only actor supervision is suppressed where steering is already settled,
    requested speed is zero, and observed speed is below the gear-stop limit.
    """
    x=observations;a=actions
    hold=(np.abs(x[:,6]*vehicle['max_speed'])<=vehicle['gear_stop_speed'])
    hold&=np.abs(a[:,1]*vehicle['max_speed'])<.01
    hold&=np.abs((a[:,0]-x[:,7])*vehicle['max_steer'])<.004
    keep=~hold
    for episode in np.unique(episode_ids):keep[np.flatnonzero(episode_ids==episode)[-4:]]=True
    return keep


def demonstration_start(env,seed,kind,bay_index=None):
    rng=np.random.default_rng(seed+17000000)
    if kind in ('aisle','recovery'):
        options=dict(stage=3,start_mode='aisle')
        if bay_index is not None:options['bay_index']=bay_index
        return env.reset(seed=seed,options=options)
    if kind not in ('short','stop'):raise ValueError('Unknown demonstration kind')
    allowed=env.config.get('bootstrap',{}).get('short_target_ids')
    indices=[i for i,bay in enumerate(env.config['layout']['bays']) if allowed is None or bay['id'] in allowed]
    index=int(rng.choice(indices))
    if kind=='short':return env.reset(seed=seed,options=dict(stage=1,start_mode='curriculum',bay_index=index))
    env.reset(seed=seed,options=dict(stage=1,start_mode='curriculum',bay_index=index))
    xy=env.goal[:2]+rotation(env.goal[2])@np.array([rng.uniform(-.06,.18),rng.uniform(-.035,.035)])
    state=dict(x=float(xy[0]),y=float(xy[1]),yaw=wrap(float(env.goal[2]+rng.uniform(-.01,.01))),
               speed=0.,steer=0.,gear=int(rng.choice([-1,1])))
    return env.reset(seed=seed,options=dict(stage=1,bay_index=index,state=state,start_kind='bootstrap_stop'))


def collect(config,output,manifest_directory):
    output=Path(output)
    if output.exists():raise ValueError('Demonstration output must be new')
    output.mkdir(parents=True)
    forbidden_seeds,forbidden_poses,files=exclusions(manifest_directory)
    c=profile_config(config);b=c['bootstrap'];env=ParkingEnv(c)
    plan_asset=None
    if b.get('parallel_plan'):
        plan_asset=json.loads(Path(b['parallel_plan']).read_text())
        write_json(output/'reference_plan.json',plan_asset)
        b['parallel_plan']=str((output/'reference_plan.json').resolve())
    (output/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    report=dict(format=1,source='truth',reference_not_rl=True,exclusion_manifests=files,splits={},
                preprocessing=fingerprint(c),config_sha256=hashlib.sha256((output/'config.yaml').read_bytes()).hexdigest())
    if plan_asset is not None:report['reference_plan_sha256']=hashlib.sha256((output/'reference_plan.json').read_bytes()).hexdigest()
    seen_poses=set();seen_seeds=set();begin=time.perf_counter()
    prefix_model=prefix_norm=None
    if b.get('policy_prefix_model'):
        prefix_path=Path(b['policy_prefix_model']);prefix_model,prefix_norm=load_policy(prefix_path,load_config(prefix_path/'config.yaml'))
        report['policy_prefix_source']=str(prefix_path.resolve())
    restart=None
    if b.get('restart_reference_dataset'):
        from .parallel_parking import DemonstrationRestart
        restart=DemonstrationRestart(b['restart_reference_dataset'],c['vehicle'])
        restart.follower.update(b.get('parallel_follower',{}))
        report['restart_reference_dataset']=str(Path(b['restart_reference_dataset']).resolve())
    def make_reference(obs,use_restart=True):
        if env.bay.get('parking_style')=='parallel':
            from .parallel_parking import ParallelReference
            if restart is not None and use_restart:return restart.restart(obs,env.bay['road_side'])
            if plan_asset is not None:
                from .parallel_planner import PlannedParallelReference
                return PlannedParallelReference(env.c,plan_asset,side=env.bay['road_side'],**b.get('parallel_follower',{})),None
            return ParallelReference(env.c,**b.get('parallel_reference',{})),None
        return ReferencePolicy(SimpleNamespace(policy=None),None,c['vehicle'],
            b['teacher_stop_position'],b['teacher_stop_angle'],b.get('teacher_min_creep_speed',.12),b.get('teacher_approach_gain',.8)),None
    try:
        for split,count,first_seed in [('train',b['train_episodes'],b['train_seed']),('dev',b['dev_episodes'],b['dev_seed'])]:
            observations=[];actions=[];all_rewards=[];returns=[];episode_ids=[];episodes=[];rejections={}
            # Keep requested proportions even if one category is harder to collect.
            kinds=b.get('demo_kinds',['aisle']*6+['short']*2+['stop']*2)
            if not kinds or set(kinds)-{'aisle','short','stop','recovery'}:raise ValueError('Invalid demonstration kinds')
            with (output/f'{split}_attempts.jsonl').open('w') as ledger:
                for attempt in range(count*b['max_attempt_multiplier']):
                    if len(episodes)>=count:break
                    seed=first_seed+attempt
                    if seed in forbidden_seeds or seed in seen_seeds:raise ValueError('Train/dev/evaluation seed overlap')
                    seen_seeds.add(seed);kind=kinds[len(episodes)%len(kinds)]
                    bay_index=None
                    if b.get('balanced_targets',False) and kind in ('aisle','recovery'):
                        ids=c['simulation']['aisle_start'].get('target_ids')
                        indices=[i for i,bay in enumerate(c['layout']['bays']) if ids is None or bay['id'] in ids]
                        bay_index=indices[len(episodes)%len(indices)]
                    obs,info=demonstration_start(env,seed,kind,bay_index)
                    key=pose_key(info['initial_state'])
                    if key in forbidden_poses or key in seen_poses:raise ValueError('Train/dev/evaluation pose overlap')
                    seen_poses.add(key);initial=info['initial_state'];goal=env.goal.tolist()
                    samples=[];commands=[];rewards=[];rejection=None;prefix=[];restart_info=None;teacher=None
                    if env.paint.contact_ids(footprint(env.state,env.c)):rejection='initial_paint_contact'
                    if rejection is None and b.get('guided_prefix_steps'):
                        if prefix_model is None:raise ValueError('Guided correction requires a saved student model')
                        teacher,_=make_reference(obs,use_restart=False)
                        steps=b['guided_prefix_steps'][len(episodes)%len(b['guided_prefix_steps'])]
                        for _ in range(steps):
                            action,_=teacher.predict(obs);obs,reward,terminated,truncated,info=env.step(action)
                            prefix.append(dict(action=np.asarray(action).tolist(),reward=reward,state=info['state'],source='expert_prefix'))
                            if info['line_contact_seconds']>0 or terminated or truncated:
                                rejection='guided_expert_'+info['reason'];break
                        if rejection is None:
                            for _ in range(b.get('guided_student_steps',1)):
                                teacher.predict(obs)  # Expert phase follows actual observed progress.
                                action,_=prefix_model.predict(prefix_norm.normalize_obs(obs.copy()),deterministic=True)
                                obs,reward,terminated,truncated,info=env.step(action)
                                prefix.append(dict(action=np.asarray(action).tolist(),reward=reward,state=info['state'],source='student_burst'))
                                if info['line_contact_seconds']>0 or terminated or truncated:
                                    rejection='guided_student_'+info['reason'];break
                        restart_info=dict(guided_expert_steps=steps,student_steps=b.get('guided_student_steps',1))
                    if rejection is None and prefix_model is not None and not b.get('guided_prefix_steps'):
                        stationary=0;previous=env.state.pose().copy();previous_steer=env.state.steer
                        for prefix_step in range(b.get('policy_prefix_steps',130)):
                            action,_=prefix_model.predict(prefix_norm.normalize_obs(obs.copy()),deterministic=True)
                            obs,reward,terminated,truncated,info=env.step(action)
                            prefix.append(dict(action=np.asarray(action).tolist(),reward=reward,state=info['state']))
                            if info['line_contact_seconds']>0:rejection='policy_prefix_paint_contact';break
                            if terminated or truncated:rejection='policy_prefix_'+info['reason'];break
                            moved=np.linalg.norm(env.state.pose()-previous)
                            stationary=stationary+1 if moved<.001 and abs(env.state.steer-previous_steer)<.005 else 0
                            previous=env.state.pose().copy();previous_steer=env.state.steer
                            if restart is not None and prefix_step>=b.get('prefix_min_steps',10):
                                _,deviation=restart.restart(obs,env.bay['road_side'])
                                if deviation['normalized_distance']>b.get('prefix_deviation_limit',2.):break
                            if prefix_step>=b.get('prefix_min_steps',10) and stationary>=3:break
                    if rejection is None and kind=='recovery':
                        # Actual bounded driving creates a displaced pose. Only the
                        # subsequent teacher commands become imitation labels.
                        rng=np.random.default_rng(seed+23000000)
                        steering=float(rng.choice([-1.,1.])*b.get('recovery_steer_norm',.12))
                        for _ in range(b.get('recovery_steps',5)):
                            action=np.array([steering,-.35/env.c['max_speed']],np.float32)
                            obs,reward,terminated,truncated,info=env.step(action)
                            prefix.append(dict(action=action.tolist(),reward=reward,state=info['state']))
                            if info['line_contact_seconds']>0:rejection='recovery_prefix_paint_contact';break
                            if terminated or truncated:rejection='recovery_prefix_'+info['reason'];break
                    if rejection is None:
                        if teacher is None:teacher,restart_info=make_reference(obs)
                        for _ in range(int(np.ceil(c['simulation']['horizon']/c['simulation']['dt']))+2):
                            action,_=teacher.predict(obs)
                            samples.append(obs.copy());commands.append(action.copy())
                            obs,reward,terminated,truncated,info=env.step(action);rewards.append(reward)
                            if info['line_contact_seconds']>0:rejection='trajectory_paint_contact';break
                            if terminated or truncated:break
                        if rejection is None and info['reason']!='success':rejection=info['reason']
                    row=dict(seed=seed,kind=kind,initial=initial,goal=goal,target_id=info['target_id'],
                             parking_style=info['parking_style'],region_id=info['region_id'],start_kind=env.start_kind,
                             accepted=rejection is None,rejection=rejection,steps=len(rewards),recovery_prefix=prefix,
                             reference_restart=restart_info)
                    ledger.write(json.dumps(row)+'\n');ledger.flush()
                    if rejection:
                        rejections[rejection]=rejections.get(rejection,0)+1;continue
                    row.update(episode_return=float(sum(rewards)+sum(x['reward'] for x in prefix)),
                               supervised_suffix_return=float(sum(rewards)),line_contact_seconds=info['line_contact_seconds'],
                               line_crossings=info['line_crossings'],position_error=info['position_error'],
                               angle_error=info['angle_error'],gear_switches=info['gear_switches'])
                    episode_ids.extend([len(episodes)]*len(rewards));observations.extend(samples);actions.extend(commands)
                    all_rewards.extend(rewards);returns.extend(discounted_returns(rewards,c['training']['gamma']))
                    episodes.append(row)
                    if len(episodes)%10==0:print(f'collect {split}: {len(episodes)}/{count}, attempts {attempt+1}',flush=True)
                if len(episodes)!=count:raise RuntimeError(f'Insufficient clean {split} demonstrations: {len(episodes)}/{count}; inspect attempt ledger')
            path=output/f'{split}.npz'
            np.savez_compressed(path,observations=np.asarray(observations,np.float32),actions=np.asarray(actions,np.float32),
                                rewards=np.asarray(all_rewards,np.float32),returns=np.asarray(returns,np.float32),
                                episode_ids=np.asarray(episode_ids,np.int64))
            report['splits'][split]=dict(episodes=episodes,samples=len(observations),rejections=rejections,
                                        sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            report['collection_seconds']=time.perf_counter()-begin;write_json(output/'dataset.json',report)
    finally:
        env.close()
        if prefix_norm is not None:prefix_norm.close()
    return report


def fit(config,dataset,source,output):
    output=Path(output)
    if output.exists():raise ValueError('Bootstrap output must be new')
    output.mkdir(parents=True);begin=time.perf_counter();c=profile_config(config);b=c['bootstrap'];t=c['training']
    torch.set_num_threads(t['threads']);torch.manual_seed(t['seed']);rng=np.random.default_rng(t['seed'])
    source=Path(source);old_config=load_config(source/'config.yaml');old,old_norm=load_policy(source,old_config)
    if old_norm is None:raise ValueError('This bootstrap expects the existing normalized checkpoint')
    base=DummyVecEnv([lambda:ParkingEnv(c)])
    same_observation=fingerprint(old_config)==fingerprint(c)
    if same_observation:norm=VecNormalize.load(source/'vecnormalize.pkl',base)
    else:
        if not b.get('allow_observation_change',False) or not b.get('recalibrate_observations',False):
            raise ValueError('Observation change requires explicit fresh model and train-only normalization')
        norm=VecNormalize(base,norm_obs=True,norm_reward=False)
    norm.training=False;norm.norm_reward=False
    model=TimedPPO('MlpPolicy',norm,device=t['device'],seed=t['seed'],learning_rate=t['learning_rate'],
                   n_steps=t['n_steps'],batch_size=t['batch_size'],n_epochs=t['n_epochs'],gamma=t['gamma'],
                   gae_lambda=t['gae_lambda'],ent_coef=t['ent_coef'],target_kl=t.get('target_kl'),
                   policy_kwargs=dict(net_arch=t['net_arch'],activation_fn={'tanh':torch.nn.Tanh,'relu':torch.nn.ReLU}[t.get('activation','tanh')]),verbose=0)
    old_state=old.policy.state_dict();new_state=model.policy.state_dict()
    copied=(old.policy.activation_fn==model.policy.activation_fn and old_state.keys()==new_state.keys()
            and all(old_state[k].shape==v.shape for k,v in new_state.items()))
    if copied:model.policy.load_state_dict(old_state);model.num_timesteps=old.num_timesteps
    elif not b.get('allow_architecture_change',False):raise ValueError('Set allow_architecture_change for a separately initialized network')
    policy=model.policy;policy.set_training_mode(True)
    with torch.no_grad():policy.log_std.copy_(torch.log(torch.tensor(b['policy_std'])))
    actor_inputs=b.get('actor_imitation_inputs')
    first_layer=policy.mlp_extractor.policy_net[0]
    feature_mask=None
    if b.get('actor_imitation_features'):
        names=observation_contract(c)[1];indices=[names.index(name) for name in b['actor_imitation_features']]
        feature_mask=torch.zeros(first_layer.in_features,dtype=torch.bool);feature_mask[indices]=True
        with torch.no_grad():first_layer.weight[:,~feature_mask].zero_()
    if actor_inputs is not None:
        if not 1<=actor_inputs<=first_layer.in_features:raise ValueError('Invalid imitation input count')
        # The numerical teacher depends only on goal/vehicle scalars. Avoid map
        # feature shortcuts during imitation; ordinary PPO unfreezes all inputs.
        with torch.no_grad():first_layer.weight[:,actor_inputs:].zero_()
    actor_params=list(policy.mlp_extractor.policy_net.parameters())+list(policy.action_net.parameters())
    critic_params=list(policy.mlp_extractor.value_net.parameters())+list(policy.value_net.parameters())
    actor=torch.optim.Adam(actor_params,lr=b['actor_learning_rate']);critic=torch.optim.Adam(critic_params,lr=b['critic_learning_rate'])
    description=json.loads((Path(dataset)/'dataset.json').read_text());data={}
    if description['preprocessing']!=fingerprint(c):raise ValueError('Demonstration input/control contract differs')
    if hashlib.sha256((Path(dataset)/'config.yaml').read_bytes()).hexdigest()!=description['config_sha256']:
        raise ValueError('Demonstration configuration hash mismatch')
    if b.get('recalibrate_observations',False):
        with np.load(Path(dataset)/'train.npz') as training_samples:
            norm.obs_rms=RunningMeanStd(shape=norm.observation_space.shape)
            norm.obs_rms.update(training_samples['observations'])
    suppressed={}
    for split in ('train','dev'):
        path=Path(dataset)/f'{split}.npz'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=description['splits'][split]['sha256']:raise ValueError('Dataset hash mismatch')
        with np.load(path) as d:
            raw=d['observations']
            weights=np.where(np.linalg.norm(raw[:,:2]*12.,axis=1)<.3,b.get('terminal_weight',1.),1.)
            weights*=np.where(np.abs(d['actions'][:,1])<.04,b.get('stop_action_weight',3.),1.)
            if b.get('suppress_stationary_holds',False):
                keep=stationary_hold_mask(raw,d['actions'],d['episode_ids'],c['vehicle'])
                suppressed[split]=int((~keep).sum());weights*=keep
            if b.get('command_change_weight',1.)!=1.:
                if not c.get('observation',{}).get('control_history',False):raise ValueError('Command-change weighting requires recorded control history')
                names=observation_contract(c)[1]
                previous=[names.index('last_target_steer/max'),names.index('last_target_speed/max')]
                changed=np.max(np.abs(d['actions']-raw[:,previous]),axis=1)>.1
                weights*=np.where(changed,b['command_change_weight'],1.)
            styles=b.get('style_weights',{})
            if styles:
                episode_weights=np.array([styles.get(e.get('parking_style','rviz_rear'),1.) for e in description['splits'][split]['episodes']])
                weights*=episode_weights[d['episode_ids']]
            source_weights=b.get('source_weights',{})
            if source_weights:
                episode_weights=np.array([next((value for name,value in source_weights.items()
                    if name in e.get('sample_origin','')),1.) for e in description['splits'][split]['episodes']])
                weights*=episode_weights[d['episode_ids']]
            data[split]=dict(x=torch.tensor(norm.normalize_obs(raw)),y=torch.tensor(d['actions']),weight=torch.tensor(weights,dtype=torch.float32),
                             value=torch.tensor(d['returns']).reshape(-1,1))
    with torch.no_grad():
        policy.value_net.weight.zero_();policy.value_net.bias.fill_(data['train']['value'].mean())
    def losses(split):
        d=data[split]
        prediction=policy.get_distribution(d['x']).distribution.mean
        effective=prediction.clamp(-1,1) if b.get('bounded_action_loss',False) else prediction
        loss=((effective-d['y'])**2).mean()
        value=((policy.predict_values(d['x'])-d['value'])**2).mean()
        action_weights=torch.tensor(b.get('action_loss_weights',[1.,1.]),dtype=torch.float32)
        errors=bounded_action_errors(prediction,d['y']) if b.get('bounded_action_loss',False) else (prediction-d['y'])**2
        weighted=((errors*action_weights).mean(1)*d['weight']).mean()
        return float(loss),float(value),float(weighted)
    initial=losses('dev');best=float('inf');best_state=None;best_epoch=0
    with (output/'supervised_loss.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['epoch','train_action_mse','dev_action_mse','train_value_mse','dev_value_mse','dev_weighted_action_mse'])
        for epoch in range(1,b['epochs']+1):
            if b.get('actor_lr_decay',False) and epoch==int(b['epochs']*.6):
                for group in actor.param_groups:group['lr']*=.2
            for indices in np.array_split(rng.permutation(len(data['train']['x'])),max(1,int(np.ceil(len(data['train']['x'])/b['batch_size'])))):
                d=data['train'];x=d['x'][indices];y=d['y'][indices]
                prediction=policy.get_distribution(x).distribution.mean
                # Balanced terminal commands matter as much as long reverse approaches.
                weights=d['weight'][indices]
                action_weights=torch.tensor(b.get('action_loss_weights',[1.,1.]),dtype=torch.float32)
                errors=bounded_action_errors(prediction,y) if b.get('bounded_action_loss',False) else (prediction-y)**2
                actor_loss=((errors*action_weights).mean(1)*weights).mean()
                actor.zero_grad();actor_loss.backward()
                if actor_inputs is not None:first_layer.weight.grad[:,actor_inputs:]=0.
                if feature_mask is not None:first_layer.weight.grad[:,~feature_mask]=0.
                torch.nn.utils.clip_grad_norm_(actor_params,1.);actor.step()
                value_loss=((policy.predict_values(x)-d['value'][indices])**2).mean()/100.
                critic.zero_grad();value_loss.backward();torch.nn.utils.clip_grad_norm_(critic_params,1.);critic.step()
            with torch.no_grad():tr=losses('train');dev=losses('dev')
            writer.writerow([epoch,tr[0],dev[0],tr[1],dev[1],dev[2]]);stream.flush()
            selection=dev[2] if b.get('dev_selection','action_mse')=='weighted_action_mse' else dev[0]
            if selection<best:
                best=selection;best_unweighted=dev[0];best_weighted=dev[2];best_epoch=epoch;best_state=copy.deepcopy(policy.state_dict())
            if epoch%20==0:print(f'BC epoch {epoch}: dev action MSE {dev[0]:.6f}',flush=True)
    policy.load_state_dict(best_state);policy.set_training_mode(False)
    save_bundle(model,c,output/'model',norm)
    report=dict(source=str(source.resolve()),dataset=str(Path(dataset).resolve()),algorithm='SB3 PPO MLP behavior cloning + value regression',
                reference_controller_at_inference=False,selection_split='independent demonstration dev',
                best_epoch=best_epoch,initial_dev_action_mse=initial[0],final_dev_action_mse=best_unweighted,
                final_dev_weighted_action_mse=best_weighted,dev_selection=b.get('dev_selection','action_mse'),
                inherited_timesteps=model.num_timesteps,supervised_updates_not_environment_timesteps=True,
                policy_std=b['policy_std'],optimizer_reset=True,wall_seconds=time.perf_counter()-begin)
    report['actor_imitation_inputs']=actor_inputs
    report['actor_imitation_features']=b.get('actor_imitation_features')
    report['source_weights_copied']=copied
    report['network_architecture']=t['net_arch'];report['activation']=t.get('activation','tanh')
    report['observation_statistics_recalibrated_from_train_only']=b.get('recalibrate_observations',False)
    report['source_observation_compatible']=same_observation
    report['action_loss_weights']=b.get('action_loss_weights',[1.,1.]);report['stop_action_weight']=b.get('stop_action_weight',3.)
    report['bounded_action_loss']=b.get('bounded_action_loss',False)
    report['suppressed_stationary_actor_labels']=suppressed
    write_json(output/'bootstrap.json',report);norm.close();old_norm.close()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('collect');p.add_argument('--output',required=True);p.add_argument('--manifests',default='rear_parking/configs')
    p=sub.add_parser('fit');p.add_argument('--dataset',required=True);p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    args=parser.parse_args();config=load_config(args.config)
    result=collect(config,args.output,args.manifests) if args.command=='collect' else fit(config,args.dataset,args.source,args.output)
    print(json.dumps({k:v for k,v in result.items() if k!='splits'},indent=2),flush=True)


if __name__=='__main__':main()
