"""Verified docking corrections from policy-visited training-map states."""
import argparse
import copy
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from parking_rl.env import load_config
from parking_rl.learning import load_policy,write_json
from parking_rl.multimap_env import MultiMapParkingEnv
from parking_rl.parallel_refinement import terminal_command,lateral_correction_plan
from parking_rl.ordinary_transfer import reference_action
from parking_rl.parallel_planner import ParallelPlanner
from parking_rl.response_reference import ResponseReference,reference_observation


def init(bundle,planned):
    global env,model,norm,use_planning
    use_planning=planned
    c=load_config(Path(bundle)/'config.yaml');env=MultiMapParkingEnv(c);model,norm=load_policy(bundle,c)


def collect(seed):
    torch.manual_seed(seed)
    obs,info=env.reset(seed=seed)
    row=dict(seed=seed,mode='on_policy_docking',accepted=False,map=env.current_map,target=env.bay['id'],
        style=env.bay.get('parking_style','ordinary'),options=dict(stage=3,map_key=env.current_map,
            bay_index=next(i for i,b in enumerate(env.config['layout']['bays'])if b['id']==env.bay['id']),
            state=info['state'],start_kind=env.start_kind,randomize_guard=True))
    for step in range(400):
        p,a=env.errors()
        if p<(.9 if use_planning else .7) and a<(.20 if use_planning else .10) and (use_planning or terminal_command(env) is not None):break
        action,_=model.predict(norm.normalize_obs(obs.copy()),deterministic=seed%2==0)
        obs,_,t,u,info=env.step(action)
        if t or u:return dict(row,reason=info['reason']),None
    else:return dict(row,reason='never_near_docking'),None
    row['policy_prefix_steps']=step;row['correction_start']=env.state.to_dict()
    follower=None
    if use_planning:
        row['mode']='on_policy_planned_docking'
        if terminal_command(env) is None:
            plan=lateral_correction_plan(env)
            if plan is None:
                planner=ParallelPlanner(env,margin=0.)
                if env.soft_boundary_active():planner.drivable=copy.copy(env.drivable);planner.drivable.margin=0.
                try:plan=planner.solve(env.state,max_seconds=12.,max_nodes=16000,resolution=.045,length=.20,yaw_resolution=.02,target_direction=-1,gear_cost=.7)
                except (RuntimeError,ValueError)as exc:return dict(row,error=str(exc)),None
            row['used_lateral_shunt']=bool(plan.get('training_only'))
            follower=ResponseReference(env.c,plan,speed=.15,decision_dt=env.sim['dt'],
                feedback=dict(stop_hold_s=.5,heading_gain=.8,cross_track_gain=.6,progress_mode='position'))
            grid=np.sort(np.array(env.sim['action_encoding']['steering'])*env.c['max_steer']);follower.tolerance=float(np.diff(grid).max()/2+.004)
    xs=[];ys=[]
    for _ in range(120):
        command=follower.predict(reference_observation(env.estimate,obs))[0] if follower is not None and follower.index<len(follower.segments) else terminal_command(env)
        if command is None and use_planning:
            plan=lateral_correction_plan(env)
            if plan is not None:
                follower=ResponseReference(env.c,plan,speed=.12,decision_dt=env.sim['dt'],
                    feedback=dict(stop_hold_s=.5,heading_gain=.8,cross_track_gain=.6,progress_mode='position'))
                grid=np.sort(np.array(env.sim['action_encoding']['steering'])*env.c['max_steer']);follower.tolerance=float(np.diff(grid).max()/2+.004)
                command=follower.predict(reference_observation(env.estimate,obs))[0]
                row['used_lateral_shunt']=True
        if command is None:break
        action=reference_action(env,command);xs.append(obs.copy());ys.append(action.copy())
        obs,_,t,u,info=env.step(action)
        if t or u or info['line_crossings']:break
    row.update(reason=info['reason'],accepted=info['reason']=='success' and not info['line_crossings'],
               decisions=len(xs),switches=info['gear_switches'],elapsed=info['elapsed'])
    return row,(np.array(xs,np.float32),np.array(ys,np.int64)) if row['accepted'] else None


def main():
    p=argparse.ArgumentParser();p.add_argument('bundle');p.add_argument('output');p.add_argument('--count',type=int,default=180)
    p.add_argument('--planned',action='store_true')
    a=p.parse_args();root=Path(a.output);root.mkdir(parents=True,exist_ok=False);data={'train':[],'dev':[]};reports=[]
    with mp.get_context('spawn').Pool(6,initializer=init,initargs=(a.bundle,a.planned))as pool:
        for row,values in pool.imap_unordered(collect,range(251185000,251185000+a.count)):
            row['split']='dev'if row['seed']%5==0 else'train';reports.append(row)
            if values is not None:
                data[row['split']].append((row,values));print('accepted',row['split'],row['map'],row['target'],row['decisions'],flush=True)
            write_json(root/'report.json',reports)
    for split,items in data.items():
        if not items:continue
        np.savez_compressed(root/(split+'.npz'),observations=np.concatenate([v[0]for _,v in items]),
            actions=np.concatenate([v[1]for _,v in items]),sampling_weights=np.concatenate([np.ones(len(v[0]))/len(v[0])for _,v in items]),
            episode_ids=np.concatenate([np.full(len(v[0]),r['seed'])for r,v in items]))
    print('accepted totals',{k:len(v)for k,v in data.items()},flush=True)


if __name__=='__main__':main()
