"""Audited offline demonstrations and a neural warm start for near-bay PPO.

The planner is a training-data producer only. Its result must finish successfully
through the unmodified Gym actuator, footprint, map and parking checks. Neither
evaluation poses nor planner state/path enter the neural policy at inference.
"""
import argparse
import copy
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch
import yaml
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .env import ParkingEnv, load_config
from .geometry import rotation, wrap
from .learning import TimedPPO, load_policy, save_bundle, write_json, fingerprint,demonstration_weights
from .parallel_planner import ParallelPlanner, PlannedParallelReference
from .providers import observation_contract
from .action_codec import encoding,decode,encode


def recovery_config(config):
    c=copy.deepcopy(config)
    c['observation'].update(goal_frame_features=True,control_history=True)
    c['direct_ppo']['required_observation_inputs']=len(observation_contract(c)[1])
    c['training'].update(n_steps=512,total_rollout_steps=4096,batch_size=256,n_epochs=4,gamma=.997,
        gae_lambda=.98,learning_rate=3e-5,ent_coef=0.,target_kl=.01,
        freeze_obs_normalization=True,exploration_std_bounds=[.03,.15])
    c['training'].pop('demonstration_anchor',None)
    # Keep every original bay and realistic D/stopped reset; no internal resets.
    return c


def categorical_config(config):
    c=recovery_config(config);maximum=c['vehicle']['max_steer'];wheelbase=c['vehicle']['wheelbase']
    special=[math.atan(math.tan(maximum)*scale)/maximum for scale in (.55,.6,.7,.8,.85)]
    steering=sorted(set(np.linspace(-1.,1.,41).tolist()+special+[-s for s in special]))
    speeds=sorted(set(np.linspace(-1.,1.,21).tolist()+[-.2/.35,.2/.35]))
    c['simulation']['action_encoding']=dict(kind='categorical_commands_v1',steering=steering,speed=speeds)
    c['training'].update(use_sde=False,sde_sample_freq=-1,policy_kwargs={},net_arch=[128,128])
    c['training'].pop('exploration_std_bounds',None)
    c['recovery_collection']=dict(feedback=True)
    return c


def pose_key(row):
    return tuple(round(float(row['state'][k]),7) for k in ('x','y','yaw','speed','steer','gear'))


def split_jobs(config,manifests,per_group=1):
    """Only original training-bank poses; dev and every eval split excluded."""
    forbidden=set();hashes={}
    for path in manifests:
        p=Path(path);data=json.loads(p.read_text())
        if data['split'] not in ('validation','held_out'):raise ValueError('Expected evaluation manifest')
        hashes[str(p.resolve())]=hashlib.sha256(p.read_bytes()).hexdigest()
        forbidden.update(pose_key(case['options']) for case in data['cases'])
    groups={}
    for row in config['direct_ppo']['training_starts']:
        if pose_key(row) in forbidden:raise ValueError('Training bank overlaps evaluation')
        groups.setdefault((row['bay_index'],row['start_kind']),[]).append(row)
    jobs=[];seen=set()
    for group,rows in sorted(groups.items()):
        if len(rows)<per_group+1:raise ValueError('Need independent dev pose per group')
        for rank in range(per_group+1):
            row=copy.deepcopy(rows[rank*len(rows)//(per_group+1)])
            if pose_key(row) in seen:raise ValueError('Duplicate demonstration start')
            seen.add(pose_key(row))
            jobs.append(dict(id=len(jobs),split='dev' if rank==per_group else 'train',
                options=row,seed=181000000+len(jobs)))
    return jobs,hashes


def replay_plan(env,options,plan,speed,seed=181):
    obs,info=env.reset(seed=seed,options=options)
    settings=env.config.get('recovery_collection',{})
    if settings.get('feedback',False):
        from .response_reference import ResponseReference
        teacher=ResponseReference(env.c,plan,speed=speed,decision_dt=env.sim['dt'],
            feedback=dict(stop_hold_s=0.,heading_gain=1.2,cross_track_gain=.8,progress_mode='position'))
    else:teacher=PlannedParallelReference(env.c,plan,speed=speed,decision_dt=env.sim['dt'])
    rng=np.random.default_rng(seed)
    x=[];y=[];rewards=[];states=[]
    for _ in range(math.ceil(env.sim['horizon']/env.sim['dt'])+2):
        action,_=teacher.predict(obs)
        # The legacy reference emits vehicle-max units. Gym uses command-cap
        # units; rescale labels before applying exactly the recorded action.
        action[1]*=env.c['max_speed']/env.command_speed_cap()
        if settings.get('feedback',False) and abs(action[1])>.2:
            # These are actual bounded commands through the ordinary actuator,
            # not teleported poses or fabricated labels. Keep only full successes.
            action+=rng.normal(0.,[.025,.03],2).astype(np.float32)
        action=np.clip(action,-1.,1.).astype(np.float32)
        applied=encode(env.config,action)
        x.append(obs.copy());y.append(applied.copy())
        obs,reward,terminated,truncated,info=env.step(applied)
        rewards.append(reward);states.append(info['state'])
        if terminated or truncated:break
    result={k:info[k] for k in ('reason','target_id','position_error','angle_error',
        'elapsed','line_crossings','gear_switches')}
    return result,np.asarray(x,np.float32),np.asarray(y,np.int64 if encoding(env.config) else np.float32),np.asarray(rewards,np.float32),states


def simple_plans(planner,state):
    """Exact straight/arc connectors before expensive general hybrid search."""
    from scipy.optimize import least_squares
    initial=np.r_[(state.pose()[:2]-planner.goal[:2])@planner.turn,wrap(state.yaw-planner.goal[2])]
    def candidate(lengths,curvatures):
        pose=initial.copy();segments=[];samples=[]
        for length,k in zip(lengths,curvatures):
            if abs(length)<1e-6:continue
            if abs(length)>25:return None
            path=np.array([planner.advance(pose,length*f,k) for f in np.linspace(0.,1.,max(2,math.ceil(abs(length)/.025)))])
            samples.extend(path);pose=path[-1]
            segments.append(dict(pose=pose.tolist(),direction=1 if length>0 else -1,
                curvature=float(k),distance=float(abs(length))))
        if np.linalg.norm(pose[:2])>1e-4 or abs(wrap(pose[2]))>1e-4:return None
        if not planner.valid(np.asarray(samples)).all():return None
        return dict(initial=initial.tolist(),segments=segments,expanded=0,seconds=0.,connector='exact analytic')
    theta=initial[2];plans=[]
    if abs(math.sin(theta))>.03:
        for scale in (1.,.85,.7,.55):
            for sign in (-1,1):
                k=sign*scale*planner.curvature_limit
                prefix=(-initial[1]+(1-math.cos(theta))/k)/math.sin(theta)
                arc=-theta/k
                middle=planner.advance(planner.advance(initial,prefix,0.),arc,k)
                plan=candidate([prefix,arc,-middle[0]],[0.,k,0.])
                if plan:plans.append(plan)
    # Two opposite arcs followed by a straight reverse finish. Solve the
    # intermediate heading analytically; prefixes provide room to turn in an
    # aisle without assuming that a straight approach is always feasible.
    for prefix in (0.,1.,2.,3.,-1.,-2.):
        start=planner.advance(initial,prefix,0.)
        for scale in (1.,.85,.7):
            for sign in (-1,1):
                k1=sign*planner.curvature_limit*scale;k2=-k1
                cosine=(-start[1]-math.cos(theta)/k1+1/k2)/(1/k2-1/k1)
                if not -1<=cosine<=1:continue
                for angle in (math.acos(cosine),-math.acos(cosine)):
                    first=(angle-theta)/k1;second=-angle/k2
                    pose=planner.advance(planner.advance(start,first,k1),second,k2)
                    plan=candidate([prefix,first,second,-pose[0]],[0.,k1,k2,0.])
                    if plan:plans.append(plan)
    if abs(theta)<.35:
        for scale in (1.,.8):
            for sign in (-1,1):
                k=sign*scale*planner.curvature_limit
                for staging in (3.8,4.8,5.8):
                    def endpoint(values):
                        prefix,first=values;second=first-theta/k
                        pose=planner.advance(initial,prefix,0.)
                        pose=planner.advance(pose,-first,k)
                        return planner.advance(pose,-second,-k)
                    result=least_squares(lambda values:endpoint(values)[:2]-[staging,0.],
                        [5.,4.],bounds=([0.,max(.01,theta/k)],[20.,10.]),max_nfev=40)
                    if np.linalg.norm(result.fun)>.001:continue
                    prefix,first=result.x;second=first-theta/k
                    plan=candidate([prefix,-first,-second,-staging],[0.,k,-k,0.])
                    if plan:plans.append(plan)
    return sorted(plans,key=lambda p:sum(s['distance'] for s in p['segments']))


def _collect_one(config,job,output,seconds):
    """Runs in a separate CPU process; failures stay visible in the ledger."""
    env=ParkingEnv(config);options=job['options'];begin=time.perf_counter();attempts=[]
    try:
        env.reset(seed=job['seed'],options=options)
        planner=ParallelPlanner(env,paint_mode='penalize',margin=.025)
        # Paint remains measured, charged and reported by Gym. Avoid an
        # expensive soft paint objective obscuring basic reachability here;
        # collision, adjacent-bay exclusion and map margins remain hard checks.
        planner.paint_union=None
        if not planner.valid([np.zeros(3)])[0]:raise ValueError('Configured final pose not drivable')
        for candidate in simple_plans(planner,env.state)[:8]:
            for speed in (.28,.20):
                result,x,y,rewards,states=replay_plan(env,options,candidate,speed,job['seed'])
                attempts.append(result)
                if result['reason']=='success':
                    return _save_demo(job,output,candidate,result,x,y,rewards,states,attempts,begin)
        if seconds<=0:
            return dict(**job,accepted=False,error='No successful exact connector replay',attempts=attempts,
                wall_seconds=time.perf_counter()-begin)
        plan=None
        try:
            from .morai_connector import connect
            initial=np.r_[(env.state.pose()[:2]-env.goal[:2])@rotation(env.goal[2]),wrap(env.state.yaw-env.goal[2])]
            plan=connect(planner,initial,np.zeros(3),maximum_seconds=2.,random_seed=job['seed'],max_candidates=3)
        except (RuntimeError,ValueError):pass
        plans=[] if plan is None else [plan,*plan.get('alternatives',[])]
        for candidate in plans:
            for speed in (.28,.20):
                result,x,y,rewards,states=replay_plan(env,options,candidate,speed,job['seed'])
                attempts.append(result)
                if result['reason']=='success':
                    return _save_demo(job,output,candidate,result,x,y,rewards,states,attempts,begin)
        env.reset(seed=job['seed'],options=options)
        plan=planner.solve(env.state,max_seconds=seconds,max_nodes=25000,
            target_direction=-1,gear_cost=1.,steering_cost=.1)
        for speed in (.28,.20):
            result,x,y,rewards,states=replay_plan(env,options,plan,speed,job['seed'])
            attempts.append(result)
            if result['reason']=='success':
                return _save_demo(job,output,plan,result,x,y,rewards,states,attempts,begin)
        return dict(**job,accepted=False,attempts=attempts,wall_seconds=time.perf_counter()-begin)
    except (RuntimeError,ValueError) as error:
        return dict(**job,accepted=False,error=str(error),attempts=attempts,wall_seconds=time.perf_counter()-begin)
    finally:env.close()


def _save_demo(job,output,plan,result,x,y,rewards,states,attempts,begin):
    path=Path(output)/'episodes'/f"{job['id']:04d}"
    path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/'samples.npz',observations=x,actions=y,rewards=rewards)
    write_json(path/'trajectory.json',dict(options=job['options'],initial=job['options']['state'],
        steps=[dict(action=a.tolist(),state=s,reward=float(r)) for a,s,r in zip(y,states,rewards)]))
    write_json(path/'plan.json',plan)
    return dict(**job,accepted=True,result=result,samples=len(x),path=str(path.resolve()),
        attempts=attempts,wall_seconds=time.perf_counter()-begin)


def collect(config,output,manifests,workers=4,per_group=1,seconds=15.):
    out=Path(output)
    if out.exists():raise ValueError('Use a new demonstration directory')
    out.mkdir(parents=True);config=recovery_config(config)
    (out/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    jobs,hashes=split_jobs(config,manifests,per_group);rows=[];begin=time.perf_counter()
    report=dict(source='offline planner physically replayed in Gym; not PPO successes',
        preprocessing=fingerprint(config),exclusion_manifests=hashes,completed=0,total=len(jobs),episodes=[])
    with (out/'attempts.jsonl').open('w') as ledger:
        with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(_collect_one,config,job,str(out),seconds) for job in jobs]
            for future in as_completed(futures):
                row=future.result();rows.append(row);ledger.write(json.dumps(row)+'\n');ledger.flush()
                report.update(completed=len(rows),accepted=sum(r['accepted'] for r in rows),
                    elapsed_seconds=time.perf_counter()-begin,episodes=sorted(rows,key=lambda r:r['id']))
                write_json(out/'dataset.json',report)
                print(f"demonstrations {len(rows)}/{len(jobs)}; successes {report['accepted']}",flush=True)
    return assemble(out,config,report)


def assemble(out,config,report):
    out=Path(out);rows=report['episodes'];report['splits']={}
    for split in ('train','dev'):
        episodes=[r for r in sorted(rows,key=lambda r:r['id']) if r['accepted'] and r['split']==split]
        if not episodes:raise RuntimeError(f'No successful {split} demonstrations; inspect ledger')
        x=[];y=[];rewards=[];ids=[]
        for index,row in enumerate(episodes):
            with np.load(Path(row['path'])/'samples.npz') as data:
                x.extend(data['observations']);y.extend(data['actions']);rewards.extend(data['rewards'])
                ids.extend([index]*len(data['actions']))
        np.savez_compressed(out/f'{split}.npz',observations=np.asarray(x,np.float32),
            actions=np.asarray(y,np.int64 if encoding(config) else np.float32),rewards=np.asarray(rewards,np.float32),episode_ids=np.asarray(ids,np.int64))
        report['splits'][split]=dict(episodes=len(episodes),samples=len(x),
            targets=sorted({r['result']['target_id'] for r in episodes}),
            sha256=hashlib.sha256((out/f'{split}.npz').read_bytes()).hexdigest())
    report['config_sha256']=hashlib.sha256((out/'config.yaml').read_bytes()).hexdigest()
    write_json(out/'dataset.json',report);return report


def merge_collections(primary,extras,output):
    """Preserve collection evidence and use one explicit final train/dev split."""
    primary=Path(primary);out=Path(output)
    if out.exists():raise ValueError('Use a new merged dataset directory')
    config=load_config(primary/'config.yaml');description=json.loads((primary/'dataset.json').read_text())
    rows=copy.deepcopy(description['episodes']);index={pose_key(row['options']):row for row in rows}
    sources=[str(primary.resolve())]
    for source in extras:
        source=Path(source);other=load_config(source/'config.yaml')
        if any(config[k]!=other[k] for k in ('vehicle','simulation','layout','reward','observation')):
            raise ValueError('Demonstration physics or observations differ')
        for candidate in json.loads((source/'dataset.json').read_text())['episodes']:
            row=index.get(pose_key(candidate['options']))
            if row is None or row['accepted'] or not candidate['accepted']:continue
            # Keep the PRIMARY split and ID. Old unused development labels may
            # become train only if the new explicit split assigns them there.
            row.update(accepted=True,result=candidate['result'],path=candidate['path'],
                samples=candidate['samples'],source_collection=str(source.resolve()))
        sources.append(str(source.resolve()))
    out.mkdir(parents=True);(out/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    description.update(episodes=rows,accepted=sum(row['accepted'] for row in rows),source_collections=sources)
    return assemble(out,config,description)


def transfer_features(old,model,old_config,config):
    """Retain learned compatible hidden weights, map first-layer input names."""
    incoming=old.policy.state_dict();outgoing=model.policy.state_dict()
    old_names=observation_contract(old_config)[1];names=observation_contract(config)[1];copied=[]
    for key,value in incoming.items():
        if not key.startswith('mlp_extractor.'):continue
        if key.endswith('_net.0.weight'):
            outgoing[key].zero_()
            rows=min(outgoing[key].shape[0],value.shape[0])
            for i,name in enumerate(old_names):outgoing[key][:rows,names.index(name)]=value[:rows,i]
            copied.append(key)
        elif key in outgoing and outgoing[key].shape==value.shape:
            outgoing[key]=value.clone();copied.append(key)
        elif key in outgoing and outgoing[key].ndim==value.ndim:
            slices=tuple(slice(0,min(a,b)) for a,b in zip(outgoing[key].shape,value.shape))
            outgoing[key][slices]=value[slices];copied.append(key+' (compatible block)')
    model.policy.load_state_dict(outgoing);model.num_timesteps=old.num_timesteps
    return copied


def action_prediction(policy,x):
    """The actual bounded deterministic command, including gSDE's tanh."""
    return policy.get_distribution(x).get_actions(deterministic=True)


def imitation_errors(policy,x,y,categorical):
    distribution=policy.get_distribution(x)
    if categorical:
        return torch.stack([-head.log_prob(y[:,i].long()) for i,head in enumerate(distribution.distribution)],dim=1)
    return (distribution.get_actions(deterministic=True)-y).square()


def _replay_existing(config,row,output,replica):
    env=ParkingEnv(config)
    job=dict(id=row['id']*10+replica,options=row['options'],split=row['split'],seed=192000000+row['id']*10+replica)
    plan=json.loads((Path(row['path'])/'plan.json').read_text());attempts=[];begin=time.perf_counter()
    try:
        for speed in (.28,.20):
            result,x,y,rewards,states=replay_plan(env,row['options'],plan,speed,job['seed'])
            attempts.append(result)
            if result['reason']=='success':return _save_demo(job,output,plan,result,x,y,rewards,states,attempts,begin)
        return dict(**job,accepted=False,attempts=attempts)
    finally:env.close()


def categorical_replays(dataset,output,workers=4,replicas=3):
    source=Path(dataset);out=Path(output)
    if out.exists():raise ValueError('Use a new categorical dataset directory')
    config=categorical_config(load_config(source/'config.yaml'))
    description=json.loads((source/'dataset.json').read_text());out.mkdir(parents=True)
    (out/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    rows=[];jobs=[(row,i) for row in description['episodes'] if row['accepted']
        for i in range(replicas if row['split']=='train' else 1)]
    report=dict(source='Categorical feedback commands physically replayed in Gym; not neural successes',
        source_collection=str(source.resolve()),preprocessing=fingerprint(config),
        exclusion_manifests=description['exclusion_manifests'],total=len(jobs),episodes=[])
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(_replay_existing,config,row,str(out),i) for row,i in jobs]
        for future in as_completed(futures):
            rows.append(future.result());report.update(episodes=sorted(rows,key=lambda r:r['id']),completed=len(rows),
                accepted=sum(r['accepted'] for r in rows))
            write_json(out/'dataset.json',report)
            print(f"categorical replays {len(rows)}/{len(jobs)}; successes {report['accepted']}",flush=True)
    return assemble(out,config,report)


def fit(dataset,source,output,epochs=300):
    out=Path(output)
    if out.exists():raise ValueError('Use a new fit directory')
    out.mkdir(parents=True);dataset=Path(dataset);config=load_config(dataset/'config.yaml');t=config['training']
    categorical=bool(encoding(config))
    if not categorical:t.setdefault('exploration_std_bounds',[.03,.15])
    t['net_arch']=[128,128]
    description=json.loads((dataset/'dataset.json').read_text())
    if hashlib.sha256((dataset/'config.yaml').read_bytes()).hexdigest()!=description['config_sha256']:
        raise ValueError('Demonstration config hash mismatch')
    for path,digest in description['exclusion_manifests'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise ValueError('Evaluation manifest changed since demonstration collection')
    for split in ('train','dev'):
        if hashlib.sha256((dataset/f'{split}.npz').read_bytes()).hexdigest()!=description['splits'][split]['sha256']:
            raise ValueError('Demonstration samples changed')
    torch.set_num_threads(1);torch.manual_seed(t['seed']);rng=np.random.default_rng(t['seed'])
    old_config=load_config(Path(source)/'config.yaml');old,old_norm=load_policy(source,old_config)
    norm=VecNormalize(DummyVecEnv([lambda:ParkingEnv(config)]),norm_obs=True,norm_reward=False)
    data={}
    try:
        for split in ('train','dev'):
            with np.load(dataset/f'{split}.npz') as d:data[split]={k:d[k].copy() for k in d.files}
        # Recalibrate only from successful TRAIN trajectories, including new
        # observable goal-frame/control-history features. Dev/eval never update it.
        norm.obs_rms=RunningMeanStd(shape=norm.observation_space.shape)
        norm.obs_rms.update(data['train']['observations']);norm.training=False;norm.norm_reward=False
        model=TimedPPO('MlpPolicy',norm,seed=t['seed'],device='cpu',learning_rate=t['learning_rate'],
            n_steps=t['n_steps'],batch_size=t['batch_size'],n_epochs=t['n_epochs'],gamma=t['gamma'],
            gae_lambda=t['gae_lambda'],ent_coef=t['ent_coef'],target_kl=t['target_kl'],
            use_sde=not categorical,sde_sample_freq=-1 if categorical else 8,
            policy_kwargs=dict(net_arch=t['net_arch'],**({} if categorical else dict(squash_output=True,log_std_init=-4.))))
        copied=transfer_features(old,model,old_config,config);policy=model.policy
        names=observation_contract(config)[1]
        actor_features=[name for name in names if 'ray_' not in name and name not in
            ('target_valid','age/5','position_sigma/1','yaw_sigma/0.5')]
        feature_mask=torch.tensor([name in actor_features for name in names])
        first_layer=policy.mlp_extractor.policy_net[0]
        # Refit heads once after observed saturated/unsuccessful old actions.
        with torch.no_grad():
            torch.nn.init.orthogonal_(policy.action_net.weight,gain=.01);policy.action_net.bias.zero_()
            policy.value_net.weight.zero_();policy.value_net.bias.zero_()
            first_layer.weight[:,~feature_mask].zero_()
        actor_params=list(policy.mlp_extractor.policy_net.parameters())+list(policy.action_net.parameters())
        critic_params=list(policy.mlp_extractor.value_net.parameters())+list(policy.value_net.parameters())
        actor=torch.optim.Adam(actor_params,lr=5e-4);critic=torch.optim.Adam(critic_params,lr=5e-4)
        tensors={}
        for split,d in data.items():
            raw=d['observations'];actions=d['actions'];returns=np.zeros(len(actions),np.float32)
            for episode in np.unique(d['episode_ids']):
                total=0.
                for i in np.flatnonzero(d['episode_ids']==episode)[::-1]:
                    total=float(d['rewards'][i])+t['gamma']*total;returns[i]=total
            # Retain terminal stops and motion/shift labels. Balance long turns
            # against short but essential braking and centered-stop commands.
            weights=demonstration_weights(raw,actions,config)
            tensors[split]=(torch.as_tensor(norm.normalize_obs(raw)),torch.as_tensor(actions),
                torch.as_tensor(weights,dtype=torch.float32),torch.as_tensor(returns[:,None]))
        best=float('inf');best_state=None;curve=[];begin=time.perf_counter()
        for epoch in range(epochs):
            if epoch==int(epochs*.7):
                for group in actor.param_groups:group['lr']*=.2
            x,y,w,returns=tensors['train']
            for indices in np.array_split(rng.permutation(len(x)),max(1,math.ceil(len(x)/512))):
                errors=(imitation_errors(policy,x[indices],y[indices],categorical)*torch.tensor([1.,4.])).mean(1)
                loss=(errors*w[indices]).mean()
                actor.zero_grad();loss.backward();first_layer.weight.grad[:,~feature_mask]=0.
                torch.nn.utils.clip_grad_norm_(actor_params,1.);actor.step()
                value_loss=(policy.predict_values(x[indices])-returns[indices]).square().mean()/100.
                critic.zero_grad();value_loss.backward();torch.nn.utils.clip_grad_norm_(critic_params,1.);critic.step()
            with torch.no_grad():
                dx,dy,dw,_=tensors['dev'];errors=imitation_errors(policy,dx,dy,categorical)
                dev=float(((errors*torch.tensor([1.,4.])).mean(1)*dw).mean())
                curve.append(dict(epoch=epoch+1,dev_action_loss=float(errors.mean()),dev_weighted_loss=dev))
                if dev<best:best=dev;best_state=copy.deepcopy(policy.state_dict());best_epoch=epoch+1
            if (epoch+1)%25==0:
                print(f"BC epoch {epoch+1}/{epochs}: dev {'NLL' if categorical else 'MSE'} {curve[-1]['dev_action_loss']:.5f}",flush=True)
                write_json(out/'fit_progress.json',dict(curve=curve,best_epoch=best_epoch))
        policy.load_state_dict(best_state)
        # Gentle exploration around a demonstrated command; do not maximize
        # entropy again toward saturated steering and arbitrary gear switches.
        if not categorical:
            with torch.no_grad():
                latent=policy.mlp_extractor.forward_actor(policy.extract_features(tensors['train'][0]))
                rms=float(torch.sqrt(latent.square().sum(1).mean()))
                policy.log_std.fill_(math.log(.08/max(rms,1e-3)))
        config['training']['demonstration_anchor']=dict(dataset=str(dataset.resolve()),
            sha256=description['splits']['train']['sha256'],steps=16,batch_size=256,coefficient=1.,action_weights=[1.,4.])
        config['recovery']=dict(source_bundle=str(Path(source).resolve()),dataset=str(dataset.resolve()),
            inference='Neural PPO only; no planner or demonstration lookup',normalization='train-only recalibration')
        save_bundle(model,config,out/'model',norm)
        report=dict(source=str(source),copied_hidden_parameters=copied,observation_inputs=len(observation_contract(config)[1]),
            best_epoch=best_epoch,dev_weighted_loss=best,loss_kind='categorical_nll' if categorical else 'action_mse',
            curve=curve,wall_seconds=time.perf_counter()-begin,
            inherited_timesteps=model.num_timesteps,supervised_updates_not_environment_steps=True,
            evaluation_labels_used=False,planner_at_inference=False,imitation_features=actor_features,
            network_architecture=t['net_arch'],event_weight=10.,action_loss_weights=[1.,4.])
        write_json(out/'fit.json',report);return report
    finally:
        norm.close()
        if old_norm is not None:old_norm.close()


def assess(bundle,cases,output,workers=8):
    from .parallel_evaluation import evaluate_bundle
    from .learning import fixed_cases
    out=Path(output)
    if out.exists():raise ValueError('Use a new evaluation directory')
    out.mkdir(parents=True);config=load_config(Path(bundle)/'config.yaml')
    result=evaluate_bundle(bundle,config,fixed_cases(cases),workers=workers,
        progress_file=out/'progress.json',stage_limit=3,deterministic=True)
    result.update(controller='NEURAL_PPO_ONLY',planner_at_inference=False,commands_sent=False)
    write_json(out/'evaluation.json',result);print(result['aggregate'],flush=True);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('collect');c.add_argument('--config',required=True);c.add_argument('--output',required=True)
    c.add_argument('--manifests',nargs='+',required=True);c.add_argument('--workers',type=int,default=4)
    c.add_argument('--per-group',type=int,default=1);c.add_argument('--seconds',type=float,default=15.)
    c.add_argument('--feedback',action='store_true')
    f=sub.add_parser('fit');f.add_argument('--dataset',required=True);f.add_argument('--source',required=True)
    f.add_argument('--output',required=True);f.add_argument('--epochs',type=int,default=300)
    m=sub.add_parser('merge');m.add_argument('--primary',required=True);m.add_argument('--extras',nargs='+',required=True)
    m.add_argument('--output',required=True)
    r=sub.add_parser('categorical-replays');r.add_argument('--dataset',required=True);r.add_argument('--output',required=True)
    r.add_argument('--workers',type=int,default=4);r.add_argument('--replicas',type=int,default=3)
    e=sub.add_parser('assess');e.add_argument('--bundle',required=True);e.add_argument('--cases',required=True)
    e.add_argument('--output',required=True);e.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    if args.command=='collect':
        config=load_config(args.config)
        if args.feedback:config['recovery_collection']=dict(feedback=True)
        collect(config,args.output,args.manifests,args.workers,args.per_group,args.seconds)
    elif args.command=='fit':fit(args.dataset,args.source,args.output,args.epochs)
    elif args.command=='merge':merge_collections(args.primary,args.extras,args.output)
    elif args.command=='categorical-replays':categorical_replays(args.dataset,args.output,args.workers,args.replicas)
    else:assess(args.bundle,args.cases,args.output,args.workers)


if __name__=='__main__':main()
