"""Rear parking from forward approach poses; independent config and evidence."""
import argparse
import copy
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np
import yaml
from .aisle_starts import apply_start_profile,valid_aisle_start,valid_start_distance
from .env import ParkingEnv,load_config
from .far_scenarios import generate
from .geometry import rotation,wrap
from .learning import write_json,evaluate,fixed_cases,load_policy
from .parallel_planner import ParallelPlanner,PlannedParallelReference


def build(source,output):
    root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve artifacts: use a new output directory')
    c=copy.deepcopy(source);root.mkdir(parents=True)
    c['training']['freeze_obs_normalization']=False
    c['simulation'].update(stage=3,start_mode='aisle',aisle_probability=1.,initial_gear=1,
                           maneuver_drivable=True,drivable_margin_m=.02,horizon=180.)
    sampling=c['simulation']['aisle_start'];sampling.update(random_gear=False,both_directions=False,heading_jitter_rad=0.)
    profiles=[]
    specs=[('turn_15_30','goal_offset',[[-30,-15],[15,30]]),
           ('turn_30_60','goal_offset',[[-60,-30],[30,60]]),
           ('turn_75_105','goal_offset',[[-105,-75],[75,105]]),
           ('aisle_forward','aisle',None),('aisle_reverse','aisle_reverse',None),('front_facing','toward_bay',None)]
    for i,(name,mode,degrees) in enumerate(specs):
        rules=copy.deepcopy(sampling);rules.update(heading_mode=mode)
        if degrees:rules['heading_offsets_rad']=np.radians(degrees).tolist()
        else:rules['heading_jitter_rad']=math.radians(2.)
        profiles.append(dict(name=name,aisle_start=rules,simulation=dict(initial_gear=1,start_mode='aisle',
            aisle_probability=1.,maneuver_drivable=True,horizon=180.),validation=str(root/f'validation_{name}.json')))
    c['simulation']['aisle_start'].update(profiles[0]['aisle_start'])
    c['auto_training'].update(profiles=profiles,validation_gears=[1],validation_seed_base=41000000,
        comparison_manifests=[str(root/'validation_front_facing.json')],comparison_horizon_seconds=180.,
        retention_manifests=['rear_parking/configs/validation_longer_distance_95.json'],
        max_rounds=None,resume_strategy='latest',plateau_action='report')
    c['full_maneuver']=dict(scope='RViz bay/aisle map, unknown real occupancy and uncalibrated dynamics',
        starts='Whole body in aisle, initial D gear, no internal reset',path_feasibility='Requires physical probe; never implied by valid starts')
    write_json(root/'start_validation.json',dict(profiles=generate(c),path_feasibility='NOT_YET_ESTABLISHED'))
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    return c


def probe(config,profile_name,bay_id,seed,output,timeout=45.):
    root=Path(output)
    if root.exists():raise ValueError('Preserve probe evidence: use a new output')
    root.mkdir(parents=True);c=copy.deepcopy(config)
    profile=next(p for p in c['auto_training']['profiles'] if p['name']==profile_name)
    apply_start_profile(c,profile);index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==bay_id)
    env=ParkingEnv(c);begin=time.perf_counter()
    report=dict(scope='Training-only planner and physical reference, NOT a learned policy',profile=profile_name,
                bay=bay_id,seed=seed,status='searching',kinematic_feasible=False,physical_clean_success=False)
    try:
        for attempt in range(80):
            env.reset(seed=seed+attempt,options=dict(bay_index=index))
            if env.errors()[0]>=9.8:break
        else:raise RuntimeError('No sufficiently distant probe start')
        target=np.r_[(env.state.pose()[:2]-env.goal[:2])@rotation(env.goal[2]),wrap(env.state.yaw-env.goal[2])]
        report['requested_initial']=env.initial_state
        # Reverse search is geometry computation, never an inside-bay training reset.
        env.state.x,env.state.y,env.state.yaw=env.goal;env.state.speed=0.;env.state.steer=0.
        raw=ParallelPlanner(env,margin=.03).solve(env.state,max_nodes=70000,max_seconds=timeout,
            resolution=.09,yaw_resolution=.04,target=target,gear_cost=2.,steering_cost=.5,outside_angle_tolerance=.05)
        points=[raw['initial']]+[s['pose'] for s in raw['segments']];parts=[]
        for i in range(len(raw['segments'])-1,-1,-1):
            s=raw['segments'][i];parts.append(dict(pose=points[i],direction=-s['direction'],curvature=s['curvature'],distance=s['distance']))
        merged=[]
        for _,group in itertools.groupby(parts,lambda s:(s['direction'],s['curvature'])):
            a=list(group);merged.append(dict(a[-1],distance=sum(s['distance'] for s in a)))
        plan=dict(initial=points[-1],segments=merged,decision_dt=c['simulation']['dt'],search_seconds=raw['seconds'])
        xy=env.goal[:2]+rotation(env.goal[2])@np.asarray(plan['initial'][:2])
        initial=dict(x=float(xy[0]),y=float(xy[1]),yaw=wrap(env.goal[2]+plan['initial'][2]),speed=0.,steer=0.,gear=1)
        obs,_=env.reset(seed=seed,options=dict(bay_index=index,state=initial,start_kind='aisle'))
        if not valid_aisle_start(env.state,c) or not valid_start_distance(env.state,env.bay,c):raise ValueError('Search endpoint is outside requested start constraints')
        report.update(kinematic_feasible=True,initial=initial,initial_heading_error_deg=math.degrees(wrap(env.state.yaw-env.goal[2])))
        write_json(root/'plan.json',plan);teacher=PlannedParallelReference(env.c,plan);steps=[]
        for _ in range(int(math.ceil(c['simulation']['horizon']/c['simulation']['dt']))+2):
            action,_=teacher.predict(obs);obs,reward,term,trunc,info=env.step(action)
            steps.append(dict(action=action.tolist(),state=info['state'],time=info['elapsed'],reward=reward,terms=info['reward_terms']))
            if term or trunc:break
        report.update(status='physically_replayed',physical_clean_success=info['reason']=='success' and info['line_crossings']==0,
            result={k:info[k] for k in ['reason','position_error','angle_error','elapsed','gear_switches','line_crossings']},
            forward_steps=sum(s['state']['speed']>.03 for s in steps),reverse_steps=sum(s['state']['speed']<-.03 for s in steps))
        write_json(root/'trajectory.json',dict(format=1,config=c,seed=seed,options=dict(stage=3,bay_index=index,start_kind='aisle',state=initial),initial=initial,steps=steps))
    except (RuntimeError,ValueError,StopIteration) as error:
        report.update(status='unverified_or_failed',error=str(error))
    finally:
        report['wall_seconds']=time.perf_counter()-begin;write_json(root/'report.json',report);env.close()
    return report


def baseline(config,model,output):
    root=Path(output)
    if root.exists():raise ValueError('Use new baseline output')
    root.mkdir(parents=True);policy,norm=load_policy(model,config);report={}
    try:
        for p in config['auto_training']['profiles']:
            c=apply_start_profile(copy.deepcopy(config),p)
            result=evaluate(policy,c,fixed_cases(p['validation']),norm,stage_limit=3,deterministic=True)
            write_json(root/(p['name']+'.json'),result);report[p['name']]=result['aggregate']
            print(p['name'],result['aggregate'],flush=True)
        write_json(root/'summary.json',report)
    finally:
        if norm is not None:norm.close()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('build');p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    for name in ['probe','baseline']:
        p=sub.add_parser(name);p.add_argument('--config',required=True);p.add_argument('--output',required=True)
        if name=='probe':
            p.add_argument('--profile',required=True);p.add_argument('--bay',default='angled_10');p.add_argument('--seed',type=int,default=42000000);p.add_argument('--timeout',type=float,default=45.)
        else:p.add_argument('--model',required=True)
    a=parser.parse_args()
    if a.command=='build':build(load_config(a.source),a.output);print('Created independent full-maneuver profiles')
    elif a.command=='probe':print(json.dumps(probe(load_config(a.config),a.profile,a.bay,a.seed,a.output,a.timeout),indent=2))
    else:baseline(load_config(a.config),a.model,a.output)


if __name__=='__main__':main()
