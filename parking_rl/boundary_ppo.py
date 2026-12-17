"""All mapped bays, observable allowed-space boundaries, PPO-only actions."""
import argparse
import copy
import json
import math
import hashlib
import time
from pathlib import Path
import numpy as np
import yaml
from .direct_ppo import latest_bundle
from .env import ParkingEnv,load_config
from .geometry import rotation,wrap
from .learning import write_json
from .migration import upgrade_drivable


CONFIG='rear_parking/configs/ppo_boundary_v2/config.yaml'
RUN='rear_parking/runs/parking_boundary_ppo_v2'


def build(source,output,per_bay=32):
    if per_bay<8 or per_bay%4:raise ValueError('Starts per bay must be a multiple of four >=8')
    root=Path(output)
    if root.exists():raise ValueError('Preserve existing experiments: use a new output')
    source=latest_bundle(source);c=load_config(source/'config.yaml');old=copy.deepcopy(c)
    if c.get('observation')!={'paint_rays':True}:raise ValueError('Expected the trained 45-input paint policy')
    c['observation']['drivable_rays']=True
    c['simulation'].update(stage=3,maneuver_drivable=True,exclude_other_bays=True,
        drivable_margin_m=.12,live_braking_map_padding_m=0.,command_speed_cap_mps=.25)
    c['training'].update(curriculum=False,freeze_obs_normalization=True,checkpoint_every=4096,
        eval_every=4096,eval_episodes=4*len(c['layout']['bays']),stop_file=str(root/'STOP'))
    c.pop('auto_training',None);root.mkdir(parents=True)
    env=ParkingEnv(c);aisles=[np.asarray(p,float) for p in c['layout']['aisle_polygons']]
    def sample(index,seed,count):
        rng=np.random.default_rng(seed);bay=c['layout']['bays'][index]
        yaw=bay['yaw'];turn=rotation(yaw)
        goal=np.array([bay['x'],bay['y']])-turn@np.array([(c['vehicle']['front']-c['vehicle']['rear'])/2,0.])
        rows=[];attempts=0
        while len(rows)<count and attempts<count*500:
            attempts+=1;kind=len(rows)%4
            if kind==0:
                local=[rng.uniform(6.,7.5),rng.uniform(-.12,.12)];angle=rng.uniform(-.04,.04);name='rear_retention'
            elif kind==1:
                local=[rng.uniform(3.8,5.5),rng.uniform(-.15,.15)];angle=rng.uniform(-.06,.06);name='near_retention'
            elif kind==2:
                local=[rng.uniform(6.,10.),rng.choice([-1,1])*rng.uniform(.8,3.5)]
                angle=rng.uniform(-1.,1.);name='turning'
            else:
                polygon=aisles[int(rng.integers(len(aisles)))];xy=rng.uniform(polygon.min(0),polygon.max(0))
                local=(xy-goal)@turn;angle=rng.choice([-1,1])*rng.uniform(.35,math.pi);name='aisle'
            xy=goal+turn@local
            state=dict(x=float(xy[0]),y=float(xy[1]),yaw=float(wrap(float(yaw+angle))),speed=0.,steer=0.,gear=int(rng.choice([-1,1])))
            options=dict(stage=3,bay_index=index,state=state,start_kind='boundary_'+name)
            try:env.reset(seed=seed+attempts,options=options)
            except ValueError:continue
            rows.append(options)
        if len(rows)!=count:raise ValueError(f'Insufficient full-body valid starts for {bay["id"]}: {len(rows)}/{count}')
        return rows
    starts=[];validation=[];held=[]
    try:
        for index,bay in enumerate(c['layout']['bays']):
            starts.extend(sample(index,87000000+index,per_bay))
            validation.extend(sample(index,88000000+index,4))
            held.extend(sample(index,89000000+index,4))
            print(json.dumps(dict(bay=bay['id'],training_starts=per_bay,validation=4,held_out=4)),flush=True)
    finally:env.close()
    def signatures(rows):return {json.dumps(r['state'],sort_keys=True) for r in rows}
    if signatures(starts)&(signatures(validation)|signatures(held)) or signatures(validation)&signatures(held):raise ValueError('Episode start overlap')
    targets=[b['id'] for b in c['layout']['bays']]
    c['direct_ppo']=dict(training_starts=starts,target_ids=targets,source_bundle=str(source.resolve()),
        required_observation_inputs=61,
        scope='All 11 surveyed rear bays; independent whole-episode resets, no path input or teacher actions; not unseen-map or parallel-policy certification',
        action_controller='PPO at every decision',live_deployment_accepted=False)
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    for split,rows in [('validation',validation),('held_out',held)]:
        write_json(root/(split+'.json'),dict(split=split,scope=c['direct_ppo']['scope'],cases=[dict(
            name=f'{split}_{i:03d}',stage=3,seed=90000000+i+(10000 if split=='held_out' else 0),options=row) for i,row in enumerate(rows)]))
    upgrade_drivable(source,c,root/'warm_start')
    write_json(root/'provenance.json',dict(source=str(source),targets=targets,training_starts=len(starts),
        validation_starts=len(validation),held_out_starts=len(held),old_inputs=45,new_inputs=61,
        first45_weights_and_statistics_copied=True,new_input_weights_initially_zero=True,
        reward_unchanged=c['reward']==old['reward'],vehicle_unchanged=c['vehicle']==old['vehicle'],
        normalization='Frozen: first45 copied, new16 mean0/variance1 for distances/12',
        optimizer_reset=True,command_speed_cap_mps=.25,exclude_other_bays=True,
        shared_body_margin_m=.12,route_following=False,commands_sent=False))
    return c


def retained(candidate,baseline):
    """Finite per-target retention check; not a generalisation certificate."""
    previous=baseline['targets'];current=candidate.get('targets',{})
    return set(current)==set(previous) and all(
        current[key]['attempts']==previous[key]['attempts']
        and current[key]['clean_success_rate']+1e-12>=previous[key]['clean_success_rate']
        and current[key]['collision_rate']<=previous[key]['collision_rate']+1e-12
        and current[key]['line_violation_rate']<=previous[key]['line_violation_rate']+1e-12
        for key in previous)


def select(run,baseline_path,config_path=CONFIG):
    root=Path(run);baseline=json.loads(Path(baseline_path).read_text());c=load_config(config_path)
    warm=Path(config_path).parent/'warm_start'
    chosen=warm;score=(baseline['aggregate']['clean_success_rate'],-baseline['aggregate']['mean_position_error'])
    selected_step=json.loads((warm/'metadata.json').read_text())['timesteps'];considered=[]
    path=root/'validation.json';values=json.loads(path.read_text()) if path.exists() else []
    for row in values:
        policy=root/('checkpoint_'+str(row['timesteps']))
        eligible=retained(row,baseline) and (policy/'metadata.json').exists()
        considered.append(dict(step=row['timesteps'],retention_passed=eligible))
        rank=(row['aggregate']['clean_success_rate'],-row['aggregate']['mean_position_error'])
        if eligible and rank>score:
            chosen=policy;score=rank;selected_step=row['timesteps']
    result=dict(bundle=str(chosen.resolve()),timesteps=selected_step,
        selection='Per-bay clean success and line-contact retention, then aggregate clean success/position error',
        scope='Finite validation only; guarded experimental live use, not certified parking success',
        baseline=str(Path(baseline_path).resolve()),considered=considered,
        sha256={name:hashlib.sha256((chosen/name).read_bytes()).hexdigest() for name in ['model.zip','metadata.json','config.yaml','vecnormalize.pkl']})
    root.mkdir(parents=True,exist_ok=True);pending=root/'selected_policy.pending'
    write_json(pending,result);pending.replace(root/'selected_policy.json');return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',default='rear_parking/runs/parking_direct_ppo_v1')
    p.add_argument('--output',default='rear_parking/configs/ppo_boundary_v2');p.add_argument('--per-bay',type=int,default=32)
    p.add_argument('--select-run');p.add_argument('--baseline',default='rear_parking/reports/ppo_boundary_v2_baseline/evaluation.json')
    p.add_argument('--watch',action='store_true')
    a=p.parse_args()
    if a.select_run:
        import fcntl
        lease=Path(a.select_run)/'selection.lock';lease.parent.mkdir(parents=True,exist_ok=True)
        lock=lease.open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous=None
        while True:
            try:
                result=select(a.select_run,a.baseline,Path(a.output)/'config.yaml')
                state=(result['timesteps'],len(result['considered']))
                if state!=previous:print(json.dumps(result),flush=True);previous=state
            except (FileNotFoundError,json.JSONDecodeError):pass  # incomplete validation write, no fabricated result
            if not a.watch:break
            time.sleep(2.)
    else:build(a.source,a.output,a.per_bay)


if __name__=='__main__':main()
