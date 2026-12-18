"""Collect varied training-map parking completions in the unchanged simulator.

Plans are used only for offline labels. No planner or action filter is installed
in the policy. Validation maps and validation starting poses are excluded.
"""
import argparse
import copy
import json
import math
import multiprocessing as mp
from pathlib import Path
import numpy as np
from parking_rl.env import load_config
from parking_rl.geometry import rotation, wrap, box
from parking_rl.learning import write_json
from parking_rl.model import footprint
from parking_rl.multimap_env import MultiMapParkingEnv
from parking_rl.parallel_planner import ParallelPlanner
from parking_rl.parallel_refinement import terminal_command,lateral_correction_plan
from parking_rl.ordinary_transfer import reference_action
from parking_rl.response_reference import ResponseReference, reference_observation
from parking_rl.reverse_entry_progress import BayEntryProgress
from parking_rl.medium_starts import saved_starts,medium_options


def init(config):
    global env, archived, archive_actions, archive_ids
    env = MultiMapParkingEnv(load_config(config))
    source=Path(__file__).resolve().parents[1]/'runs/parking_fresh_multimap_20261118_al7pon0j/demonstrations'
    archived=[r for r in json.loads((source/'dataset.json').read_text())['episodes']
              if r.get('merged_split')=='train' and r.get('family')=='parallel'
              and r.get('scope')=='legacy_verified_manoeuvre' and r.get('accepted')]
    with np.load(source/'train.npz') as z:
        archive_actions=z['actions'].copy();archive_ids=z['episode_ids'].copy()


def collect(job):
    seed, mode = job
    rng = np.random.default_rng(seed)
    keys = [k for k, r in env.entries.items() if r['split'] == 'train']
    key = keys[seed % len(keys)]
    if mode=='bridge' or mode=='manual' and rng.random()<.6:key='main'
    env._install_map(key)
    ids = [i for i,b in enumerate(env.config['layout']['bays']) if b['id'] in env._read_map(key)['target_ids']
           and (mode in ('stop','turning_stop','docking','lateral') or b.get('parking_style') == 'parallel')]
    index = int(rng.choice(ids))
    bay = env.config['layout']['bays'][index]
    goal = np.array([bay['x'],bay['y']]) - rotation(bay['yaw']) @ [(env.c['front']-env.c['rear'])/2,0.]
    archived_trace=None
    if mode in ('manual','bridge'):
        tier='medium' if rng.random()<.7 else 'upper_middle'
        store=env.root_config['multimap_training']['editable_'+tier+'_starts']
        pose=saved_starts(store).get(key,{}).get(bay['id'])
        if pose is None:return dict(seed=seed,mode=mode,accepted=False,error='No saved training start'),None
        pose=dict(pose)
        pose['x']+=float(rng.uniform(-.05,.05));pose['y']+=float(rng.uniform(-.05,.05))
        pose['yaw']=wrap(pose['yaw']+float(rng.uniform(-.02,.02)))
        options=dict(medium_options(index,pose,tier),map_key=key,curriculum_stage=2)
    elif mode == 'archive':
        source=archived[int(rng.integers(len(archived)))]
        index=next(i for i,b in enumerate(env.config['layout']['bays']) if b['id']==source['target_id'])
        bay=env.config['layout']['bays'][index]
        main=next(b for b in env._read_map('main')['layout']['bays'] if b['id']==source['target_id'])
        offset=(env.c['front']-env.c['rear'])/2
        original_goal=np.array([main['x'],main['y']])-rotation(main['yaw'])@[offset,0.]
        goal=np.array([bay['x'],bay['y']])-rotation(bay['yaw'])@[offset,0.]
        state=source['options']['state']
        local=(np.array([state['x'],state['y']])-original_goal)@rotation(main['yaw'])
        mirror=-1 if key!='main' else 1
        local[1]*=mirror
        local+=rng.uniform([-.06,-.025],[.06,.025])
        xy=goal+rotation(bay['yaw'])@local
        options=dict(map_key=key,bay_index=index,stage=3,curriculum_stage=2,start_kind='repair_archive',randomize_guard=True,
            state=dict(x=float(xy[0]),y=float(xy[1]),yaw=wrap(bay['yaw']+mirror*wrap(state['yaw']-main['yaw'])+rng.uniform(-.006,.006)),
                       gear=state['gear'],speed=0.,steer=0.))
        archived_trace=archive_actions[archive_ids==source['merged_episode_id']].copy()
        if mirror<0:
            grid=np.array(env.sim['action_encoding']['steering'])
            archived_trace[:,0]=abs(grid[None,:]+grid[archived_trace[:,0],None]).argmin(1)
    elif mode == 'sample':
        # Match the actual mixed curriculum, including saved user starts.
        for attempt in range(30):
            obs, _ = env.reset(seed=seed+attempt*100000)
            if env.bay.get('parking_style') == 'parallel': break
        else: return dict(seed=seed, error='No parallel sample'), None
        index = next(i for i,b in enumerate(env.config['layout']['bays']) if b['id']==env.bay['id'])
        options = dict(map_key=env.current_map, bay_index=index, state=env.state.to_dict(), stage=3,
                       curriculum_stage=2, start_kind=env.start_kind, randomize_guard=True)
    else:
        if mode == 'lateral':
            clearance=(bay['width']-env.c['width'])/2-env.sim['containment_margin']-bay.get('boundary_line_width',0.)/2
            if clearance<.265:return dict(seed=seed,mode=mode,accepted=False,error='No room for a lateral-only start'),None
            local=np.array([rng.uniform(-.15,.20),rng.choice([-1,1])*rng.uniform(.255,min(.36,clearance-.005)),rng.uniform(-.008,.008)])
            velocity=0.
        elif mode == 'docking':
            local=np.array([rng.uniform(.3,.9)*(1 if rng.random()<.75 else -1),rng.uniform(-.06,.06),rng.uniform(-.06,.06)])
            velocity=0.
        elif mode in ('stop','turning_stop'):
            local = rng.uniform([-.22,-.10,-.075],[.22,.10,.075])
            velocity = float(rng.uniform(-.30,.20))
        else:
            local = rng.uniform([-.6,-.65,-.3],[1.6,.65,.3])
            velocity = 0.
        xy = goal + rotation(bay['yaw']) @ local[:2]
        options = dict(map_key=key, bay_index=index, stage=3, curriculum_stage=2,
                       start_kind='repair_'+mode, randomize_guard=True,
                       state=dict(x=float(xy[0]),y=float(xy[1]),yaw=wrap(bay['yaw']+float(local[2])),
                                  speed=velocity, steer=float(rng.uniform(-.2,.2)), gear=-1 if velocity<0 or mode=='docking' and local[0]>0 else 1))
    record = dict(seed=seed, mode=mode, options=options, accepted=False)
    try:
        obs, _ = env.reset(seed=seed, options=options)
        assert env.entries[env.current_map]['split']=='train'
        if mode=='turning_stop':
            # Real movement establishes actuator/command history before the
            # braking labels. Cover the steering angles seen at the end of a
            # turn, rather than only straight approaches and fresh resets.
            command=np.array([rng.uniform(-1.,1.),rng.uniform(-.18,-.05)/env.c['max_speed']],np.float32)
            obs,_,t,u,info=env.step(reference_action(env,command))
            if t or u or info['line_crossings'] or info['line_contact_seconds']:
                return dict(record,error='Invalid turning prelude'),None
        record.update(target=env.bay['id'], map=env.current_map, style=env.bay.get('parking_style','ordinary'))
        entry = BayEntryProgress(box(env.bay), footprint(env.state,env.c),1.)
        record['initial_fraction'] = entry.best_fraction
        plan = None
        tail=None;tail_step=0
        if mode == 'lateral':
            plan=lateral_correction_plan(env)
            if plan is None:return dict(record,error='No valid lateral shunt'),None
        elif mode not in ('stop','turning_stop','docking','archive'):
            planner = ParallelPlanner(env, margin=.005, paint_mode='hard')
            if env.soft_boundary_active():
                planner.drivable = copy.copy(env.drivable); planner.drivable.margin=0.
            if mode=='bridge':
                candidates=[]
                for source in archived:
                    original=next(b for b in env._read_map('main')['layout']['bays'] if b['id']==source['target_id'])
                    origin=np.array([original['x'],original['y']])-rotation(original['yaw'])@[(env.c['front']-env.c['rear'])/2,0.]
                    s=source['options']['state']
                    local=(np.array([s['x'],s['y']])-origin)@rotation(original['yaw'])
                    if not (3.5<local[0]<6 and local[1]<-2):continue
                    target=np.r_[local,wrap(s['yaw']-original['yaw'])]
                    distance=np.linalg.norm(((env.state.pose()[:2]-env.goal[:2])@rotation(env.goal[2]))-local)
                    candidates.append((distance+(0 if source['target_id']==env.bay['id'] else 2),source,target))
                _,source,target=min(candidates,key=lambda x:x[0])
                plan=planner.solve(env.state,max_nodes=18000,max_seconds=20.,resolution=.10,length=.4,
                    yaw_resolution=.04,target=target,target_direction=source['options']['state']['gear'],
                    outside_position_tolerance=.045,outside_angle_tolerance=.015)
                tail=archive_actions[archive_ids==source['merged_episode_id']].copy()
            else:
              try:
                plan = planner.solve(env.state, max_nodes=24000, max_seconds=25. if mode=='manual' else 5., resolution=.09,
                                     length=.35, yaw_resolution=.04, target_direction=-1, gear_cost=1.5)
              except RuntimeError:
                partial=getattr(planner,'best_effort_plan',None)
                if (mode!='manual' or partial is None or partial['goal_position_error_m']>.8
                        or partial['goal_angle_error_rad']>.10):raise
                # This is NOT accepted as success. The unmodified simulator
                # must still complete the path plus a checked docking action.
                plan=partial
        xs, ys = [], []
        follower = None
        if plan:
            follower=ResponseReference(env.c,plan,speed=.12 if mode=='lateral' else .15 if mode in ('manual','bridge') else .25,decision_dt=env.sim['dt'],
                feedback=dict(stop_hold_s=.5,heading_gain=.8,cross_track_gain=.6,progress_mode='position'))
            grid=np.sort(np.asarray(env.sim['action_encoding']['steering'])*env.c['max_steer'])
            follower.tolerance=float(np.diff(grid).max()/2+.004)
        for step in range(400):
            if archived_trace is not None and step<len(archived_trace):
                action=archived_trace[step]
                command=None
            elif follower is not None and follower.index<len(follower.segments):
                command=follower.predict(reference_observation(env.estimate,obs))[0]
            elif tail is not None and tail_step<len(tail):
                action=tail[tail_step];tail_step+=1;command=None
            else:
                command=terminal_command(env)
                if command is None and mode=='lateral':
                    plan=lateral_correction_plan(env)
                    if plan is not None:
                        follower=ResponseReference(env.c,plan,speed=.12,decision_dt=env.sim['dt'],
                            feedback=dict(stop_hold_s=.5,heading_gain=.8,cross_track_gain=.6,progress_mode='position'))
                        grid=np.sort(np.array(env.sim['action_encoding']['steering'])*env.c['max_steer']);follower.tolerance=float(np.diff(grid).max()/2+.004)
                        command=follower.predict(reference_observation(env.estimate,obs))[0]
                if command is None:
                    record['error']='No verified terminal correction';break
            if command is not None:action=reference_action(env,command)
            xs.append(obs.copy());ys.append(action.copy())
            obs,_,t,u,info=env.step(action)
            if info['line_crossings'] or info['line_contact_seconds'] or t or u:break
        else: record['error']='Decision limit'
        if xs:
            record.update(reason=info['reason'], switches=info['gear_switches'], elapsed=info['elapsed'],
                          decisions=len(xs),crossings=info['line_crossings'],
                          accepted=info['reason']=='success' and info['line_crossings']==0 and info['line_contact_seconds']==0)
        return record, (np.asarray(xs,np.float32), np.asarray(ys,np.int64)) if record['accepted'] else None
    except (ValueError, RuntimeError) as exc:
        record['error']=str(exc)
        return record,None


def main():
    p=argparse.ArgumentParser();p.add_argument('config');p.add_argument('output')
    p.add_argument('--count',type=int,default=240);p.add_argument('--workers',type=int,default=6)
    p.add_argument('--archive',action='store_true')
    p.add_argument('--manual',action='store_true')
    p.add_argument('--stop-only',action='store_true')
    p.add_argument('--bridge',action='store_true')
    p.add_argument('--docking',action='store_true')
    p.add_argument('--lateral',action='store_true')
    p.add_argument('--turning-stop',action='store_true')
    a=p.parse_args();root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    modes=['archive','archive','stop'] if a.archive else ['sample','correction','stop']
    base=251135000 if a.archive else 251125000
    if a.manual:modes=['manual']*3;base=251145000
    if a.stop_only:modes=['stop']*3;base=251155000
    if a.bridge:modes=['bridge']*3;base=251165000
    if a.docking:modes=['docking']*3;base=251175000
    if a.lateral:modes=['lateral']*3;base=251195000
    if a.turning_stop:modes=['turning_stop']*3;base=251205000
    jobs=[(base+i, modes[i%3]) for i in range(a.count)]
    reports=[];data={'train':[],'dev':[]}
    with mp.get_context('spawn').Pool(a.workers,initializer=init,initargs=(a.config,)) as pool:
        for r,d in pool.imap_unordered(collect,jobs):
            r['split']='dev' if (r['seed']//3)%5==0 else 'train'
            reports.append(r)
            if d is not None:
                data[r['split']].append((r,d))
                print('accepted',r['split'],r['mode'],r['map'],r['target'],r['decisions'],flush=True)
            write_json(root/'report.json',reports)
    for split,items in data.items():
        if not items:continue
        np.savez_compressed(root/(split+'.npz'),observations=np.concatenate([d[0] for _,d in items]),
            actions=np.concatenate([d[1] for _,d in items]),
            sampling_weights=np.concatenate([np.full(len(d[0]),1/len(d[0])) for _,d in items]),
            episode_ids=np.concatenate([np.full(len(d[0]),r['seed']) for r,d in items]))
    print('accepted totals',{k:len(v) for k,v in data.items()},flush=True)


if __name__=='__main__':main()
