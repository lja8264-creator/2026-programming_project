"""Offline current-pose recovery with one consistent expert manoeuvre family.

The route is a demonstration producer only. All supervised and PPO evaluations
run the neural policy without a route input. Original releases stay untouched.
"""
import copy,json,math,time
from pathlib import Path
import numpy as np
import yaml
from parking_rl.direct_live import direct_snapshot_start
from parking_rl.env import load_config
from parking_rl.execution_model import ExecutionParkingEnv
from parking_rl.learning import fingerprint,write_json,train,load_policy,evaluate
from parking_rl.parallel_planner import ParallelPlanner
from parking_rl.parking_recovery import simple_plans
from parking_rl.response_reference import ResponseReference
from parking_rl.stall_demonstrations import fit

ROOT=Path('rear_parking/runs/coupled_current_20261110_01')
SOURCE=Path('rear_parking/runs/parking_recovery_fit_20261110_02/model')


def replay(config,options,plan,seed,noise=True):
    env=ExecutionParkingEnv(config);rng=np.random.default_rng(seed)
    try:
        obs,info=env.reset(options=options,seed=seed)
        teacher=ResponseReference(env.c,plan,speed=.2,decision_dt=.5,
            feedback=dict(stop_hold_s=0.,heading_gain=1.2,cross_track_gain=.8,progress_mode='position'))
        x=[];y=[];rewards=[];states=[]
        for _ in range(480):
            action,_=teacher.predict(obs)
            if config['simulation'].get('action_speed_scale')=='command_cap':
                action[1]*=env.c['max_speed']/env.command_speed_cap()
            if noise and abs(action[1])>.1:
                action+=rng.normal(0.,[.008,.008],2).astype(np.float32)
            action=np.clip(action,-1,1).astype(np.float32)
            x.append(obs.copy());y.append(action.copy())
            obs,reward,term,trunc,info=env.step(action)
            rewards.append(reward);states.append(info['state'])
            if term or trunc:break
        return info,np.asarray(x),np.asarray(y),np.asarray(rewards),states
    finally:env.close()


def main():
    ROOT.mkdir(exist_ok=False);dataset=ROOT/'dataset';dataset.mkdir()
    c=load_config(SOURCE/'config.yaml');c['direct_ppo'].update(live_map_region_veto=False,
        live_speed_deadband_mps=.05,launch_steering_mode='continuous_low_speed',target_ids=['bay_17'],
        required_observation_inputs=68,runtime_policy_label='coupled_current_neural68')
    c['simulation']['horizon']=240.
    c['training'].update(num_envs=2,eval_every=10**12,stop_file=str((ROOT/'STOP').resolve()))
    c['training'].pop('resume_timestep_floor',None);c['training'].pop('demonstration_anchor',None)
    c['execution_model']=dict(gear_ack_delay_s=.08842676499989466,control_period_s=.04,
        steering_mode='continuous_low_speed')
    snapshot=json.loads(Path('rear_parking/reports/coupled_control_current_snapshot.json').read_text())
    state,notes=direct_snapshot_start(snapshot,c);state.update(steer=0.,gear=-1,speed=0.)
    options=dict(state=state,stage=3,bay_index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']=='bay_17'),start_kind='coupled_current_training')
    env=ExecutionParkingEnv(c);env.reset(options=options)
    planner=ParallelPlanner(env,paint_mode='penalize');planner.drivable=None;planner.paint_union=None
    plans=[p for p in simple_plans(planner,env.state) if p['segments'][-1]['direction']==-1];env.close()
    print('Analytic feasible candidates',len(plans),flush=True);attempts=[];selected=None
    for number,plan in enumerate(plans[:12]):
        info,x,y,rewards,states=replay(c,options,plan,711100+number,noise=False)
        row=dict(index=number,reason=info['reason'],position_error=info['position_error'],angle_error=info['angle_error'],elapsed=info['elapsed'])
        attempts.append(row);write_json(ROOT/'planner_attempts.json',attempts);print(row,flush=True)
        if info['reason']=='success':selected=plan;break
    if selected is None:raise RuntimeError('No physically successful canonical expert; no neural labels emitted')
    write_json(ROOT/'canonical_plan.json',selected)
    rows=[];samples={split:dict(x=[],y=[],r=[],ids=[]) for split in ('train','dev')}
    for number in range(32):
        split='train' if number<24 else 'dev'
        info,x,y,rewards,states=replay(c,options,selected,711200+number)
        row=dict(number=number,split=split,accepted=info['reason']=='success',reason=info['reason'],options=options)
        rows.append(row)
        if row['accepted']:
            s=samples[split];s['x'].extend(x);s['y'].extend(y);s['r'].extend(rewards);s['ids'].extend([number]*len(x))
            if split=='train':
                # Authentic states provide progressively longer recovery starts.
                for k in range(0,len(states)-1,8):
                    if abs(states[k]['speed'])<.025:
                        c['direct_ppo'].setdefault('local_curriculum_starts',[]).append(dict(options,state=states[k]))
        write_json(dataset/'collection.json',dict(episodes=rows,source='offline physical canonical expert',ppo_success=False))
        print('Demonstrations',number+1,'accepted',sum(r['accepted'] for r in rows),flush=True)
    import hashlib
    description=dict(preprocessing=fingerprint(c),source='canonical offline expert with physical command gating',
        ppo_success=False,commands_sent=False,dev_role='Independent action-noise episodes; NOT independent start-pose evaluation',
        episodes=rows,splits={})
    for split,s in samples.items():
        if not s['x']:raise RuntimeError('No successful '+split+' demonstrations')
        np.savez_compressed(dataset/f'{split}.npz',observations=np.asarray(s['x'],np.float32),
            actions=np.asarray(s['y'],np.float32),rewards=np.asarray(s['r'],np.float32),episode_ids=np.asarray(s['ids']))
        description['splits'][split]=dict(samples=len(s['x']),sha256=hashlib.sha256((dataset/f'{split}.npz').read_bytes()).hexdigest())
    write_json(dataset/'dataset.json',description)
    c['direct_ppo']['training_starts']=[options]+c['direct_ppo'].pop('local_curriculum_starts',[])
    (ROOT/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    write_json(ROOT/'recorded.json',dict(options=options))
    validation=[]
    for i,(dx,dy,da) in enumerate([(.08,0.,0.),(-.08,0.,0.),(0.,.08,.01),(0.,-.08,-.01)]):
        opt=copy.deepcopy(options);opt['state']['x']+=dx;opt['state']['y']+=dy;opt['state']['yaw']+=da
        validation.append(dict(name=f'coupled_validation_{i}',stage=3,seed=711500+i,options=opt))
    write_json(ROOT/'validation.json',dict(split='validation',cases=validation))
    # Use the same plant+guard factory for training and all subsequent evaluation.
    # The standard fit helper's general validation uses a simpler plant, so its
    # outputs are diagnostic only; the authoritative check below uses execution.
    fit(ROOT,dataset,SOURCE,ROOT/'fit',epochs=2000,recalibrate=True)
    m,n=load_policy(ROOT/'fit/model',c)
    try:
        r=evaluate(m,c,validation,n,env_factory=ExecutionParkingEnv,record=ROOT/'fit_execution_trace')
        write_json(ROOT/'fit_execution_validation.json',r)
        print('Neural coupled validation',r['aggregate'],flush=True)
    finally:n.close()
    c['training']['demonstration_anchor']=dict(dataset=str(dataset.resolve()),sha256=description['splits']['train']['sha256'],
        steps=8,batch_size=256,coefficient=.3,action_weights=[1.,4.])
    report=train(c,ROOT/'ppo',8192,ROOT/'validation.json',ROOT/'fit/model',ExecutionParkingEnv)
    m,n=load_policy(ROOT/'ppo/final',c)
    try:
        r=evaluate(m,c,validation,n,env_factory=ExecutionParkingEnv,record=ROOT/'ppo_execution_trace')
        write_json(ROOT/'ppo_execution_validation.json',r)
        print('PPO coupled validation',r['aggregate'],flush=True)
    finally:n.close()
    write_json(ROOT/'result.json',dict(ppo_benchmark=report,validation=r['aggregate'],commands_sent=False,
        scope='Current position neighbourhood only; broad parking and MORAI unverified'))


if __name__=='__main__':main()
