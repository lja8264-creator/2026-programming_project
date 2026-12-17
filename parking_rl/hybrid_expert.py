"""Offline Hybrid A* labels, accepted only after full shared-Gym execution."""
import copy
import hashlib
import json
import math
import pickle
from pathlib import Path
import time
import numpy as np
from .generalization_env import GeneralizationParkingEnv
from .parallel_planner import ParallelPlanner
from .response_reference import ResponseReference,reference_observation
from .ordinary_transfer import reference_action
from .learning import fingerprint,load_policy,write_json
from .geometry import intersects,box
from .model import footprint
from .study_sampling import pose_key


SNAPSHOT_FIELDS=('state','actuator','elapsed','steps','hold','last_action','observed_stopped_time',
    'observed_approach_side','line_active','line_crossings','line_contact_seconds','line_hit_ids',
    'center_metrics','previous_error','previous_center_quality','entry_complete','maneuver_monitor',
    'stop_behavior','boundary_near_seconds','alignment_correction','initial_state')


def capture_state(env):
    return dict(values={key:copy.deepcopy(getattr(env,key)) for key in SNAPSHOT_FIELDS},
        observation=env.observation().copy())


def restore_state(env,snapshot):
    for key,value in snapshot['values'].items():setattr(env,key,copy.deepcopy(value))
    env.done=False;env.estimate=env.provider.read(env)
    np.testing.assert_array_equal(env.observation(),snapshot['observation'])


def rollout(config,options,seed=202611161,timeout=4.,speed=.25,snapshot=None):
    env=GeneralizationParkingEnv(config);begin=time.perf_counter()
    report=dict(accepted=False,seed=seed,options=copy.deepcopy(options),expert='Hybrid A* + stopped-steering tracking',
        planner_only_success=False,vehicle_commands_sent=False)
    try:
        initial=copy.deepcopy(options)
        if snapshot and initial['state']['gear']==0:initial['state']['gear']=1
        obs,info=env.reset(seed=seed,options=initial)
        if snapshot:restore_state(env,snapshot);obs=env.observation()
        report['target_id']=env.bay['id'];report['initial']=env.state.to_dict()
        report['scope']='partial' if intersects(footprint(env.state,env.c),box(env.bay)) else 'whole_maneuver'
        # Search at a steering angle that exists in the recipient's action bins.
        bins=np.asarray(config['simulation']['action_encoding']['steering']);fraction=float(bins[bins>0][int((bins>0).sum()*.7)])
        scale=math.tan(fraction*env.c['max_steer'])/math.tan(env.c['max_steer'])
        planner=ParallelPlanner(env,margin=.015,paint_mode='hard',curvature_scale=scale)
        if env.soft_boundary_active():
            planner.drivable=copy.copy(env.drivable);planner.drivable.margin=0.
        plan=planner.solve(env.state,max_nodes=30000,max_seconds=timeout,resolution=.08,length=.3,
            yaw_resolution=.035,target_direction=-1,gear_cost=1.5)
        report['plan']=plan
        follower=ResponseReference(env.c,plan,speed=speed,decision_dt=env.sim['dt'],
            feedback=dict(stop_hold_s=.5,heading_gain=.8,cross_track_gain=.6,progress_mode='position'))
        x=[];actions=[];rewards=[];states=[]
        for _ in range(math.ceil(env.sim['horizon']/env.sim['dt'])+2):
            command=follower.predict(reference_observation(env.estimate,obs))[0]
            if follower.index>=len(follower.segments) and env.state.gear==1:
                command=np.array([0.,-.08/env.c['max_speed']],np.float32)
            action=reference_action(env,command)
            x.append(obs.copy());actions.append(action.copy())
            obs,reward,term,trunc,info=env.step(action);rewards.append(reward);states.append(info['state'])
            if term or trunc:break
        report.update({k:info[k] for k in ('reason','position_error','angle_error','elapsed','line_crossings','gear_switches')})
        report.update(decisions=len(actions),accepted=info['reason']=='success' and info['line_crossings']==0,
            wall_seconds=time.perf_counter()-begin)
        return report,dict(observations=np.asarray(x,np.float32),actions=np.asarray(actions,np.int64),
            rewards=np.asarray(rewards,np.float32),states=states)
    except (ValueError,RuntimeError) as error:
        report.update(error=str(error),wall_seconds=time.perf_counter()-begin)
        return report,None
    finally:env.close()


def write_dataset(root,config,accepted,attempts):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    seen={};width=len(fingerprint(config)['names'])
    from .action_codec import decode
    for row,data in accepted:
        if not row.get('accepted') or row.get('reason')!='success' or row.get('line_crossings')!=0:
            raise ValueError('Unverified expert episode cannot become a training label')
        key=pose_key(row['options'])
        if key in seen and seen[key]!=row['split']:raise ValueError('Expert train/dev start overlap')
        seen[key]=row['split']
        n=len(data['actions'])
        if n<1 or data['observations'].shape!=(n,width) or data['rewards'].shape!=(n,):
            raise ValueError('Invalid expert sample shapes')
        if not np.isfinite(data['observations']).all() or not np.isfinite(data['rewards']).all():
            raise ValueError('Nonfinite expert samples')
        decode(config,data['actions'])
    report=dict(preprocessing=fingerprint(config),expert='Hybrid A* physically executed labels',
        reference_controller_at_inference=False,vehicle_commands_sent=False,splits={},episodes=[],attempts=attempts)
    for split in ('train','dev'):
        chosen=[(r,d) for r,d in accepted if r['split']==split]
        if not chosen:raise ValueError('No verified '+split+' expert trajectories; keep failed collection audit')
        arrays={key:[] for key in ('observations','actions','rewards','episode_ids','sampling_weights')}
        for i,(row,data) in enumerate(chosen):
            for key in ('observations','actions','rewards'):arrays[key].append(data[key])
            n=len(data['actions']);arrays['episode_ids'].append(np.full(n,i,np.int64))
            arrays['sampling_weights'].append(np.full(n,1./(len(chosen)*n),np.float64))
            report['episodes'].append(dict(row,npz_episode_id=i,split=split,samples=n))
        path=root/(split+'.npz');np.savez_compressed(path,**{key:np.concatenate(parts) for key,parts in arrays.items()})
        report['splits'][split]=dict(samples=sum(len(d['actions']) for _,d in chosen),episodes=len(chosen),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    write_json(root/'dataset.json',report)
    return report


def collect(config,root,reserved,per_target=2,timeout=4.,stop=None):
    """Sample training starts, never development/test starts, and audit failures."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(202611162)
    bank=config['direct_ppo']['training_starts'];accepted=[];attempts=[];seen=set(reserved)
    targets=config['direct_ppo']['target_ids']
    for target in targets:
        candidates=[r for r in bank if config['layout']['bays'][r['bay_index']]['id']==target]
        partial_names=('ordinary_near_entry_partial','parallel_finish','parallel_entry')
        partial=[r for r in candidates if r['start_kind'] in partial_names]
        broad=[r for r in candidates if r['start_kind'] not in partial_names]
        successful=0
        for scope,choices,required,budget in [('partial',partial,per_target,6),('whole_maneuver',broad,1,2)]:
            if not choices:continue
            for split in ('train','dev'):
                for attempt in range(budget):
                    if stop and Path(stop).exists():raise InterruptedError('Expert collection stopped; original checkpoints preserved')
                    base=copy.deepcopy(choices[(attempt+(0 if split=='train' else 9))%len(choices)])
                    base['state']['x']+=float(rng.uniform(-.015,.015));base['state']['y']+=float(rng.uniform(-.015,.015))
                    if pose_key(base) in seen:continue
                    seen.add(pose_key(base))
                    seed=202611163+len(attempts)
                    row,data=rollout(config,base,seed,timeout=timeout)
                    row.update(split=split,collection_origin='fresh_training_start',requested_scope=scope)
                    if row['accepted'] and row['scope']!=scope:
                        row.update(accepted=False,error='Actual start does not match requested expert scope')
                    if row['accepted']:
                        folder=root/'trajectories'/f'episode_{len(accepted):04d}'
                        write_json(folder/'trajectory.json',dict(initial=row['initial'],states=data['states'],actions=data['actions'].tolist()))
                        accepted.append((row,data));successful+=1
                    attempts.append(row)
                    write_json(root/'collection_progress.json',dict(target=target,attempts=len(attempts),accepted=len(accepted),rows=attempts))
                    if sum(r['target_id']==target and r['split']==split and r['scope']==scope for r,_ in accepted)>=required:break
        print(json.dumps(dict(stage='expert',target=target,accepted=successful,attempts=len(attempts))),flush=True)
    report=write_dataset(root,config,accepted,attempts)
    report['covered_targets']=sorted({row['target_id'] for row,_ in accepted})
    report['missing_targets']=sorted(set(targets)-set(report['covered_targets']))
    report['partial_and_whole_counts']={scope:sum(row['scope']==scope for row,_ in accepted) for scope in ('partial','whole_maneuver')}
    report['expert_environment_steps']=sum(row.get('decisions',0) for row in attempts)
    write_json(root/'dataset.json',report);return report


def dagger(config,bundle,source_dataset,root,reserved,limit=16,timeout=4.,stop=None):
    """Query expert from states actually visited by the frozen student policy.

    A recovery is admitted only if the expert then completes the shared task.
    Learner-failed/invalid states are never rewritten into successful labels.
    Dev trajectories stay disjoint and are never rolled out by the student.
    """
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    model,norm=load_policy(bundle,config);env=GeneralizationParkingEnv(config)
    source=Path(source_dataset);desc=json.loads((source/'dataset.json').read_text());queries=[];accepted=[];seen=set(reserved)
    seen.update(pose_key(r['options']) for r in desc['episodes'] if r['split']=='dev')
    recipes=[r for r in desc['episodes'] if r['split']=='train'];learner_steps=0
    try:
        for recipe in recipes:
            if len(queries)>=limit:break
            if stop and Path(stop).exists():raise InterruptedError('DAgger stopped')
            obs,_=env.reset(seed=recipe['seed']+100000,options=recipe['options'])
            for step in range(30):
                action,_=model.predict(norm.normalize_obs(obs.copy()) if norm else obs,deterministic=True)
                obs,_,term,trunc,info=env.step(action);learner_steps+=1
                if term or trunc:break
                if step not in (5,15,25):continue
                options=dict(stage=3,bay_index=recipe['options']['bay_index'],start_kind='dagger_student_state',
                    state=env.state.to_dict())
                if pose_key(options) in seen:continue
                seen.add(pose_key(options))
                snapshot=capture_state(env)
                snapshot_path=root/'query_snapshots'/f'query_{len(queries):04d}.pkl'
                snapshot_path.parent.mkdir(parents=True,exist_ok=True)
                snapshot_path.write_bytes(pickle.dumps(snapshot))
                row,data=rollout(config,options,recipe['seed']+1000000+len(queries),timeout=timeout,snapshot=snapshot)
                row.update(split='train',collection_origin='dagger_exact_student_state',
                    snapshot=str(snapshot_path),snapshot_sha256=hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
                    queried_student_state=env.state.to_dict(),student_step=step+1)
                queries.append(row)
                if row['accepted']:accepted.append((row,data))
                write_json(root/'dagger_queries.json',dict(queries=queries,accepted=len(accepted),student_steps=learner_steps,
                    exact_moving_state_dagger=True))
                if len(queries)>=limit:break
    finally:
        env.close()
        if norm:norm.close()
    # Keep the independent original dev set, and aggregate original train data.
    for split in ('train','dev'):
        with np.load(source/(split+'.npz')) as z:arrays={k:z[k].copy() for k in z.files}
        for row in desc['episodes']:
            if row['split']!=split:continue
            mask=arrays['episode_ids']==row['npz_episode_id']
            accepted.append((copy.deepcopy(row),{k:arrays[k][mask] for k in ('observations','actions','rewards')}))
    result=write_dataset(root,config,accepted,queries)
    result.update(student_environment_steps=learner_steps,expert_queries=len(queries),
        accepted_new_recoveries=sum(r.get('collection_origin')=='dagger_exact_student_state' for r,_ in accepted),
        exact_moving_state_dagger=True)
    write_json(root/'dataset.json',result);return result
