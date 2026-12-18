"""Offline full-body terminal alignment curriculum with measured plant variation.

The deterministic expert is only a label producer. It uses observable goal-frame
pose and command/gear history. Neural evaluation has no expert or reference path.
"""
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy,hashlib,json,math
import multiprocessing as mp
from pathlib import Path
import numpy as np
import yaml
from parking_rl.direct_live import direct_snapshot_start
from parking_rl.env import load_config
from parking_rl.execution_model import ExecutionParkingEnv
from parking_rl.geometry import rotation
from parking_rl.hierarchy import relative_pose
from parking_rl.learning import fingerprint,write_json,load_policy,evaluate,train
from parking_rl.providers import observation_contract
from parking_rl.stall_demonstrations import fit

ROOT=Path('rear_parking/runs/terminal_alignment_20261110_02')
SOURCE=Path('rear_parking/deployments/morai_coupled_current_v2_20261110/policy')


def expert(env,obs):
    x,y,heading=map(float,relative_pose(obs));gear=env.state.gear
    names=observation_contract(env.config)[1]
    last_speed=float(obs[names.index('last_target_speed/max')])*env.c['max_speed']
    if env.success_geometry():return np.array([env.state.steer/env.c['max_steer'],0.],np.float32)
    s=max(0.,x-.1)
    end_y=(y+(y-heading)*s)*math.exp(-s)
    end_heading=(heading+(y-heading)*s)*math.exp(-s)
    room=max(.01,min(.18,((env.bay['width']-env.c['width'])/2-env.sim['containment_margin']-
        env.bay.get('boundary_line_width',0.)/2)*.65))
    reverse_fits=(x>.08 and abs(end_y)+env.c['front']*abs(end_heading)<room and abs(end_heading)<min(.035,room/env.c['front']))
    if gear==1:
        forward=x<4.5 and last_speed>=-.01
    else:
        forward=(last_speed>.01 and x<4.5) or not reverse_fits
    curvature=-y-2.*heading if forward else -y+2.*heading
    delta=float(np.clip(math.atan(env.kinematic_wheelbase()*curvature),-env.c['max_steer'],env.c['max_steer']))
    speed=min(.18,.6*max(4.5-x,0.)+.08) if forward else -min(.18,max(0.,.55*x))
    scale=env.command_speed_cap() if env.sim.get('action_speed_scale')=='command_cap' else env.c['max_speed']
    return np.clip([delta/env.c['max_steer'],speed/scale],-1.,1.).astype(np.float32)


def collect_one(config,options,number,split):
    env=ExecutionParkingEnv(config);rng=np.random.default_rng(812100+number)
    try:
        obs,info=env.reset(seed=812100+number,options=options)
        x=[];y=[];rs=[];states=[]
        for _ in range(480):
            action=expert(env,obs)
            if abs(action[1])>.1:action=np.clip(action+rng.normal(0.,[.003,.003],2),-1,1).astype(np.float32)
            x.append(obs.copy());y.append(action.copy())
            obs,reward,term,trunc,info=env.step(action);rs.append(reward);states.append(info['state'])
            if term or trunc:break
        result=dict(number=number,split=split,options=options,accepted=info['reason']=='success',
            reason=info['reason'],position_error=info['position_error'],angle_error=info['angle_error'],
            elapsed=info['elapsed'],gear_switches=info['gear_switches'])
        if result['accepted']:
            path=ROOT/'dataset'/f'episode_{number:03d}';path.mkdir()
            np.savez_compressed(path/'samples.npz',observations=np.asarray(x,np.float32),actions=np.asarray(y,np.float32),
                rewards=np.asarray(rs,np.float32),episode_ids=np.full(len(x),number))
            write_json(path/'trajectory.json',dict(options=options,steps=[dict(state=s,action=a.tolist(),reward=float(r)) for s,a,r in zip(states,y,rs)]))
            result['path']=str(path)
        return result
    finally:env.close()


def main():
    ROOT.mkdir(exist_ok=False);(ROOT/'dataset').mkdir()
    c=load_config(SOURCE/'config.yaml');c['simulation']['horizon']=240.
    c['direct_ppo'].update(live_speed_deadband_mps=.05,launch_steering_mode='continuous_low_speed',
        runtime_policy_label='terminal_alignment_neural68',balanced_scenarios=True)
    c['direct_ppo'].pop('stopped_initialization',None);c['direct_ppo'].pop('start_admission',None)
    c['execution_model'].update(effective_wheelbase_m=2.8555944233572506,
        effective_wheelbase_range_m=[2.77,2.91])
    c['training'].update(num_envs=2,eval_every=10**12,stop_file=str((ROOT/'STOP').resolve()))
    c['training'].pop('demonstration_anchor',None);c['training'].pop('resume_timestep_floor',None)
    # Archived stopped measured pose is a training example, never current ego
    # feedback. The live vehicle may be running another user-selected trial.
    trace=Path('rear_parking/reports/coupled_current_active_01/live/events.jsonl')
    ticks=[row for line in trace.read_text().splitlines() if (row:=json.loads(line)).get('kind')=='tick']
    state=copy.deepcopy(next(row['observed']['training_state'] for row in reversed(ticks)
        if abs(row['observed']['training_state']['speed'])<.025))
    state.update(gear=-1,speed=0.,steer=0.)
    mapped=load_config('rear_parking/configs/ppo_map_catalog_v4/config.yaml')
    c['direct_ppo']['target_ids']=mapped['direct_ppo']['target_ids']
    index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']=='bay_17')
    current=dict(state=state,bay_index=index,stage=3,start_kind='terminal_current')
    env=ExecutionParkingEnv(c);env.reset(options=current);goal=env.goal.copy();env.close()
    rng=np.random.default_rng(812000);jobs=[]
    ids=c['direct_ppo']['target_ids']
    for number in range(9+len(ids)*4):
        row=copy.deepcopy(current)
        if number==0:pass
        elif number<9:
            row['state'].update(x=state['x']+float(rng.uniform(-.08,.08)),y=state['y']+float(rng.uniform(-.08,.08)),
                yaw=state['yaw']+float(rng.uniform(-.02,.02)))
        else:
            bay_id=ids[(number-9)//4]
            bay_index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==bay_id)
            probe=ExecutionParkingEnv(c);probe.reset(options=dict(current,bay_index=bay_index))
            local_goal=probe.goal.copy();probe.close();row['bay_index']=bay_index
            local=np.array([rng.uniform(-2.,1.7),rng.uniform(-.3,.3)])
            xy=local_goal[:2]+rotation(local_goal[2])@local
            row['state'].update(x=float(xy[0]),y=float(xy[1]),yaw=float(local_goal[2]+rng.uniform(-.23,.23)))
            row['start_kind']='terminal_grid'
        jobs.append((row,number,'dev' if number>=9 and (number-9)%4==3 else 'train'))
    rows=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(collect_one,c,row,number,split) for row,number,split in jobs]
        for future in as_completed(futures):
            row=future.result();rows.append(row);write_json(ROOT/'dataset/collection.json',dict(episodes=rows,
                source='offline observable feedback expert, physically replayed',ppo_success=False,commands_sent=False))
            print('Terminal demonstrations',len(rows),'accepted',sum(r['accepted'] for r in rows),'last',row['reason'],flush=True)
    description=dict(preprocessing=fingerprint(c),source='offline terminal feedback expert',ppo_success=False,
        physical_dimensions_changed=False,effective_kinematics_from='coupled_kinematics_identification.json',episodes=rows,splits={})
    for split in ('train','dev'):
        accepted=[r for r in rows if r['accepted'] and r['split']==split]
        if not accepted:raise RuntimeError('No accepted '+split+' data')
        arrays=[np.load(Path(r['path'])/'samples.npz') for r in accepted]
        try:
            np.savez_compressed(ROOT/'dataset'/f'{split}.npz',**{key:np.concatenate([a[key] for a in arrays])
                for key in ('observations','actions','rewards','episode_ids')})
        finally:
            for a in arrays:a.close()
        description['splits'][split]=dict(episodes=len(accepted),sha256=hashlib.sha256((ROOT/'dataset'/f'{split}.npz').read_bytes()).hexdigest())
    write_json(ROOT/'dataset/dataset.json',description)
    c['direct_ppo']['training_starts']=[r['options'] for r in rows if r['accepted'] and r['split']=='train']
    (ROOT/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False));write_json(ROOT/'recorded.json',dict(options=current))
    cases=[]
    for i,(dx,dy,da) in enumerate([(.09,0.,.01),(-.09,0.,-.01),(0.,.09,0.),(0.,-.09,.015)]):
        opt=copy.deepcopy(current);opt['state'].update(x=state['x']+dx,y=state['y']+dy,yaw=state['yaw']+da)
        cases.append(dict(name=f'terminal_current_validation_{i}',stage=3,seed=812300+i,options=opt))
    write_json(ROOT/'validation.json',dict(split='validation',cases=cases))
    fit(ROOT,ROOT/'dataset',SOURCE,ROOT/'fit',epochs=2500,recalibrate=True)
    model,norm=load_policy(ROOT/'fit/model',c)
    try:
        r=evaluate(model,c,cases,norm,env_factory=ExecutionParkingEnv,record=ROOT/'fit_execution_trace')
        write_json(ROOT/'fit_execution_validation.json',r);print('Terminal neural validation',r['aggregate'],flush=True)
    finally:norm.close()
    c['training']['demonstration_anchor']=dict(dataset=str((ROOT/'dataset').resolve()),
        sha256=description['splits']['train']['sha256'],steps=8,batch_size=256,coefficient=.3,action_weights=[1.,4.])
    report=train(c,ROOT/'ppo',8192,ROOT/'validation.json',ROOT/'fit/model',ExecutionParkingEnv)
    model,norm=load_policy(ROOT/'ppo/final',c)
    try:
        r=evaluate(model,c,cases,norm,env_factory=ExecutionParkingEnv,record=ROOT/'ppo_execution_trace')
        write_json(ROOT/'ppo_execution_validation.json',r);print('Terminal PPO validation',r['aggregate'],flush=True)
    finally:norm.close()
    write_json(ROOT/'result.json',dict(ppo_benchmark=report,validation=r['aggregate'],commands_sent=False,
        scope='Terminal current-pose recovery; broad parking and MORAI success unverified'))


if __name__=='__main__':main()
