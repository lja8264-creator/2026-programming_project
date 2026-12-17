"""Revalidate archived ordinary-parking plans under current Gym dynamics.

Old categorical actions are never copied/relabelled as new-speed successes.
Each accepted record is a fresh complete physical replay, offline only.
"""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .action_codec import encode
from .parallel_transfer import quantized_command
from .response_reference import ResponseReference,reference_observation
from .learning import fingerprint


def reference_action(env,command):
    if env.sim.get('action_speed_scale')!='command_cap':
        raise ValueError('Ordinary transfer requires command-cap-scaled actions')
    action=np.asarray(command,float).copy();action[0]=np.clip(action[0],-1.,1.)
    si=encode(env.config,[action[0],0.])[0]
    steer=env.config['simulation']['action_encoding']['steering'][si]*env.c['max_steer']
    cap=env.command_speed_cap(steer)
    action[1]*=env.c['max_speed']/cap
    return quantized_command(env.config,np.clip(action,-1.,1.),cap)


def replay(config,row,plan,speed,feedback=None):
    env=ParkingEnv(config);x=[];actions=[];rewards=[]
    try:
        obs,info=env.reset(seed=row['seed'],options=row['options'])
        controller=ResponseReference(env.c,plan,speed=speed,decision_dt=env.sim['dt'],
            feedback=feedback or dict(stop_hold_s=.5,heading_gain=1.2,cross_track_gain=.8,progress_mode='position'))
        for _ in range(math.ceil(env.sim['horizon']/env.sim['dt'])+2):
            command=controller.predict(reference_observation(env.estimate,obs))[0]
            if controller.index>=len(controller.segments)and env.state.gear==1:
                command=np.array([0.,-.12/env.c['max_speed']],np.float32)
            action=reference_action(env,command);x.append(obs.copy());actions.append(action.copy())
            obs,r,term,trunc,info=env.step(action);rewards.append(r)
            if term or trunc:break
        result={k:info[k]for k in ('reason','target_id','position_error','angle_error','elapsed','gear_switches','line_crossings')}
        result.update(speed=speed,decisions=len(actions))
        return result,np.asarray(x,np.float32),np.asarray(actions,np.int64),np.asarray(rewards,np.float32)
    finally:env.close()


def transfer_one(config,row,speeds=(.2,.22,.28)):
    result=copy.deepcopy(row);result['legacy_id']=row['id'];result['source_path']=row['path'];result['accepted']=False
    result['legacy_result']=result.pop('result',None);result['attempts']=[]
    result['legacy_samples']=result.pop('samples',None);result.pop('path',None)
    plan_path=Path(row['path'])/'plan.json'
    if not plan_path.exists():return dict(result,error='Archived plan missing'),None,None,None
    plan_bytes=plan_path.read_bytes();plan=json.loads(plan_bytes);attempts=[]
    for speed in speeds:
        episode,x,y,rewards=replay(config,row,plan,speed);attempts.append(episode)
        if episode['reason']=='success'and episode['line_crossings']==0:
            result.update(accepted=True,result=episode,samples=len(y),attempts=attempts,source_plan_sha256=hashlib.sha256(plan_bytes).hexdigest())
            return result,x,y,rewards
    result['attempts']=attempts
    return result,None,None,None


def collect(config_path,legacy_path,output,workers=4,limit=None):
    root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve previous transfers: choose a new output')
    root.mkdir(parents=True);c=load_config(config_path);legacy=Path(legacy_path)
    description=json.loads((legacy/'dataset.json').read_text());old=load_config(legacy/'config.yaml')
    for key in ('vehicle','layout','observation'):
        if old.get(key)!=c.get(key):raise ValueError('Legacy demonstration '+key+' differs')
    rows=[r for r in description['episodes']if r.get('accepted')]
    # Original split membership is immutable, even if a failed new-speed replay
    # would make another split look more convenient.
    rows=sorted(rows,key=lambda r:(r['split'],r['id']))
    if limit is not None:
        selected=[];seen=set()
        for row in rows:
            key=(row['split'],c['layout']['bays'][row['options']['bay_index']]['id'])
            if key not in seen:selected.append(row);seen.add(key)
        rows=selected[:limit]
    exclusions={}
    for profile in c['auto_training']['profiles']:
        for key in ('validation','held_out'):
            p=Path(profile[key]);exclusions[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    forbidden={tuple(round(float(case['options']['state'][k]),8)for k in ('x','y','yaw','gear'))for p in exclusions for case in json.loads(Path(p).read_text())['cases']}
    rows=[r for r in rows if tuple(round(float(r['options']['state'][k]),8)for k in ('x','y','yaw','gear'))not in forbidden]
    ledger=[];accepted=[]
    with ProcessPoolExecutor(max_workers=workers)as pool:
        futures=[pool.submit(transfer_one,c,row)for row in rows]
        for future in as_completed(futures):
            row,x,y,rewards=future.result();ledger.append(row)
            if row['accepted']:accepted.append((row,x,y,rewards))
            progress={'completed':len(ledger),'total':len(rows),'accepted':len(accepted),'episodes':sorted(ledger,key=lambda r:r['id'])}
            (root/'collection.json').write_text(json.dumps(progress,indent=2)+'\n')
            print(json.dumps({'completed':len(ledger),'total':len(rows),'accepted':len(accepted),'target':c['layout']['bays'][row['options']['bay_index']]['id'],'split':row['split'],'last_reason':row.get('result',{}).get('reason',(row.get('attempts')or[{}])[-1].get('reason'))}),flush=True)
    report=dict(source='Archived successful plans replayed through current 3km/h Gym; not neural policy successes',
        source_dataset=str(legacy.resolve()),preprocessing=fingerprint(c),exclusion_manifests=exclusions,
        episodes=[],splits={},total=len(ledger),accepted=len(accepted))
    for split in ('train','dev'):
        chosen=sorted([r for r in accepted if r[0]['split']==split],key=lambda r:r[0]['id'])
        if not chosen:raise ValueError('No successful new-speed '+split+' demonstrations')
        arrays={key:[]for key in ('observations','actions','rewards','episode_ids')}
        for eid,(row,x,y,rewards)in enumerate(chosen):
            report['episodes'].append(dict(row,npz_episode_id=eid))
            for key,value in [('observations',x),('actions',y),('rewards',rewards),('episode_ids',np.full(len(y),eid,np.int64))]:arrays[key].append(value)
        arrays={key:np.concatenate(parts)for key,parts in arrays.items()};path=root/(split+'.npz');np.savez_compressed(path,**arrays)
        report['splits'][split]=dict(samples=len(arrays['actions']),episodes=len(chosen),targets=sorted({row['result']['target_id']for row,*_ in chosen}),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False));(root/'dataset.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--legacy',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--limit',type=int)
    a=p.parse_args();r=collect(a.config,a.legacy,a.output,a.workers,a.limit);print(json.dumps(r['splits'],indent=2))


if __name__=='__main__':main()
