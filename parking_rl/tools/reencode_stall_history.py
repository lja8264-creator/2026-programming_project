"""Physically replay local demonstrations with the existing 68-input schema.

Actions are converted through SI targets, never padded or treated as interchangeable
normalized values. Re-encoding aborts on any physical-trajectory divergence.
"""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from parking_rl.env import load_config
from parking_rl.learning import fingerprint,write_json
from parking_rl.stall_recovery import RecoveryEnv

old_root=Path('rear_parking/runs/morai_stall_recovery_20261110_03')
source=Path('rear_parking/runs/parking_recovery_fit_20261110_02/model')
old_dataset=Path('rear_parking/runs/morai_stall_demos_20261110_01')
out=Path('rear_parking/runs/morai_stall_history_20261110_01')
out.mkdir(exist_ok=False)
old=load_config(old_root/'config.yaml');config=load_config(source/'config.yaml')
assert old['vehicle']==config['vehicle'] and old['reward']==config['reward']
assert old['layout']==config['layout']
config['direct_ppo']=copy.deepcopy(old['direct_ppo'])
config['direct_ppo']['required_observation_inputs']=68
config['training'].update(num_envs=2,eval_every=10**12,
    stop_file=str((out/'STOP').resolve()))
config['training'].pop('resume_timestep_floor',None)
config['training'].pop('demonstration_anchor',None)
(out/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
for name in ('validation.json','held_out.json','recorded.json'):
    (out/name).write_bytes((old_root/name).read_bytes())
rows=json.loads((old_dataset/'dataset.json').read_text())['episodes']
dataset=out/'dataset';dataset.mkdir();description=copy.deepcopy(json.loads((old_dataset/'dataset.json').read_text()))
description.update(preprocessing=fingerprint(config),source_dataset=str(old_dataset),
    transform='Physical replay through SI target conversion; full schema recomputed',splits={})
env=RecoveryEnv(config);reference=RecoveryEnv(old);maximum_error=0.
try:
    for split in ('train','dev'):
        xs=[];ys=[];rs=[];ids=[]
        for row in rows:
            if not row['accepted'] or row['split']!=split:continue
            path=Path(row['path'])
            trajectory=json.loads((path/'trajectory.json').read_text())
            obs,info=env.reset(options=row['options']);reference.reset(options=row['options'])
            for number,step in enumerate(trajectory['steps']):
                _,steer,speed=reference.command_targets(step['action'])
                scale=env.command_speed_cap() if env.sim.get('action_speed_scale')=='command_cap' else env.c['max_speed']
                action=np.array([steer/env.c['max_steer'],speed/scale],np.float32)
                xs.append(obs.copy());ys.append(action);ids.append(row['number'])
                obs,reward,term,trunc,info=env.step(action);rs.append(reward)
                reference.step(step['action'])
                error=float(np.max(np.abs(env.state.pose()-reference.state.pose())))
                maximum_error=max(maximum_error,error)
                if error>1e-5:raise ValueError('Physical replay diverged: '+str(error))
            if info['reason']!='success':raise ValueError('Re-encoded trajectory failed')
        np.savez_compressed(dataset/f'{split}.npz',observations=np.asarray(xs,np.float32),
            actions=np.asarray(ys,np.float32),rewards=np.asarray(rs,np.float32),episode_ids=np.asarray(ids))
        description['splits'][split]=dict(samples=len(xs),sha256=hashlib.sha256((dataset/f'{split}.npz').read_bytes()).hexdigest())
    description['max_pose_error_m_or_rad']=maximum_error
    write_json(dataset/'dataset.json',description)
    write_json(out/'experiment.json',dict(source=str(source),input_count=68,
        source_input_count=61,zero_padding=False,max_physical_pose_error=maximum_error,
        commands_sent=False,planner_at_inference=False))
finally:
    env.close();reference.close()
print('Re-encoded successful demonstrations; maximum pose error',maximum_error,flush=True)
