"""Current selected bay: consistent observable terminal feedback, neural only online."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy,hashlib,json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import yaml
from parking_rl.direct_live import direct_snapshot_start
from parking_rl.env import load_config
from parking_rl.execution_model import ExecutionParkingEnv
from parking_rl.learning import fingerprint,write_json,load_policy,evaluate,train
from parking_rl.stall_demonstrations import fit
from learn_terminal_alignment import expert

ROOT=Path('rear_parking/runs/bay19_terminal_20261110_01')
SOURCE=Path('rear_parking/deployments/morai_coupled_current_v2_20261110/policy')


def replay(config,options,number,split):
    env=ExecutionParkingEnv(config);rng=np.random.default_rng(913100+number)
    try:
        obs,info=env.reset(seed=913100+number,options=options);x=[];y=[];rs=[];states=[]
        for _ in range(480):
            action=expert(env,obs)
            if abs(action[1])>.1:action=np.clip(action+rng.normal(0.,[.003,.003],2),-1,1).astype(np.float32)
            x.append(obs.copy());y.append(action.copy())
            obs,reward,term,trunc,info=env.step(action);rs.append(reward);states.append(info['state'])
            if term or trunc:break
        row=dict(number=number,split=split,options=options,accepted=info['reason']=='success',
            reason=info['reason'],elapsed=info['elapsed'],position_error=info['position_error'],angle_error=info['angle_error'])
        if row['accepted']:
            out=ROOT/'dataset'/f'episode_{number:03d}';out.mkdir()
            np.savez_compressed(out/'samples.npz',observations=np.asarray(x,np.float32),actions=np.asarray(y,np.float32),
                rewards=np.asarray(rs,np.float32),episode_ids=np.full(len(x),number))
            write_json(out/'trajectory.json',dict(options=options,steps=[dict(action=a.tolist(),state=s,reward=float(r)) for a,s,r in zip(y,states,rs)]))
            row['path']=str(out)
        return row
    finally:env.close()


if __name__=='__main__':
    ROOT.mkdir(exist_ok=False);(ROOT/'dataset').mkdir()
    c=load_config(SOURCE/'config.yaml');c['simulation']['horizon']=240.
    c['direct_ppo'].update(target_ids=['bay_19'],live_speed_deadband_mps=.05,
        launch_steering_mode='continuous_low_speed',runtime_policy_label='bay19_terminal_neural68')
    c['direct_ppo'].pop('start_admission',None);c['direct_ppo'].pop('stopped_initialization',None)
    c['execution_model'].update(effective_wheelbase_m=2.8555944233572506,effective_wheelbase_range_m=[2.77,2.91])
    c['training'].update(num_envs=2,eval_every=10**12,stop_file=str((ROOT/'STOP').resolve()))
    c['training'].pop('demonstration_anchor',None);c['training'].pop('resume_timestep_floor',None)
    snapshot=json.loads(Path('rear_parking/reports/terminal_bay19_snapshot.json').read_text())
    state,notes=direct_snapshot_start(snapshot,c);state.update(gear=-1,steer=0.,speed=0.)
    base=dict(state=state,stage=3,bay_index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']=='bay_19'),start_kind='bay19_terminal')
    rng=np.random.default_rng(913000);jobs=[]
    for i in range(32):
        row=copy.deepcopy(base)
        if i:
            row['state'].update(x=state['x']+float(rng.uniform(-.045,.045)),y=state['y']+float(rng.uniform(-.045,.045)),
                yaw=state['yaw']+float(rng.uniform(-.01,.01)))
        jobs.append((row,i,'train' if i<24 else 'dev'))
    rows=[]
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(replay,c,*job) for job in jobs]
        for future in as_completed(futures):
            rows.append(future.result());write_json(ROOT/'dataset/collection.json',dict(episodes=rows,
                source='physically replayed observable feedback teacher',ppo_success=False,commands_sent=False))
            print('Bay19 demonstrations',len(rows),'accepted',sum(r['accepted'] for r in rows),'last',rows[-1]['reason'],flush=True)
    description=dict(preprocessing=fingerprint(c),episodes=rows,splits={},ppo_success=False,
        scope='one selected start neighbourhood; teacher labels not counted as PPO success')
    for split in ('train','dev'):
        accepted=[r for r in rows if r['accepted'] and r['split']==split]
        if not accepted:raise RuntimeError('No successful '+split+' demonstrations')
        arrays=[np.load(Path(r['path'])/'samples.npz') for r in accepted]
        try:
            np.savez_compressed(ROOT/'dataset'/f'{split}.npz',**{k:np.concatenate([a[k] for a in arrays])
                for k in ('observations','actions','rewards','episode_ids')})
        finally:
            for a in arrays:a.close()
        description['splits'][split]=dict(episodes=len(accepted),sha256=hashlib.sha256((ROOT/'dataset'/f'{split}.npz').read_bytes()).hexdigest())
    write_json(ROOT/'dataset/dataset.json',description)
    c['direct_ppo']['training_starts']=[r['options'] for r in rows if r['accepted'] and r['split']=='train']
    (ROOT/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False));write_json(ROOT/'recorded.json',dict(options=base))
    cases=[]
    for i,(dx,dy,da) in enumerate([(.08,0.,.015),(-.08,0.,-.015),(0.,.08,-.01),(0.,-.08,.01)]):
        opt=copy.deepcopy(base);opt['state'].update(x=state['x']+dx,y=state['y']+dy,yaw=state['yaw']+da)
        cases.append(dict(name=f'bay19_terminal_validation_{i}',stage=3,seed=913300+i,options=opt))
    write_json(ROOT/'validation.json',dict(split='validation',cases=cases))
    fit(ROOT,ROOT/'dataset',SOURCE,ROOT/'fit',epochs=2000,recalibrate=True)
    m,n=load_policy(ROOT/'fit/model',c)
    try:
        result=evaluate(m,c,cases,n,env_factory=ExecutionParkingEnv,record=ROOT/'neural_execution_trace')
        write_json(ROOT/'neural_execution_validation.json',result);print('Bay19 neural validation',result['aggregate'],flush=True)
    finally:n.close()
    c['training']['demonstration_anchor']=dict(dataset=str((ROOT/'dataset').resolve()),sha256=description['splits']['train']['sha256'],
        steps=8,batch_size=256,coefficient=.3,action_weights=[1.,4.])
    report=train(c,ROOT/'ppo',8192,ROOT/'validation.json',ROOT/'fit/model',ExecutionParkingEnv)
    m,n=load_policy(ROOT/'ppo/final',c)
    try:
        result=evaluate(m,c,cases,n,env_factory=ExecutionParkingEnv,record=ROOT/'ppo_execution_trace')
        write_json(ROOT/'ppo_execution_validation.json',result);print('Bay19 PPO validation',result['aggregate'],flush=True)
    finally:n.close()
    write_json(ROOT/'result.json',dict(ppo_benchmark=report,validation=result['aggregate'],commands_sent=False))
