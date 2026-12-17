"""Build farther, outside-bay PPO entries for setup-only algorithm control.

Evaluates the existing frozen policy; does not train or alter any checkpoint.
Unsupported entries remain unavailable rather than falling back to late handoff.
"""
import argparse
import copy
import json
from pathlib import Path
import yaml
from .learning import write_json
from .morai_targets import DEFAULT_CATALOG,read_catalog,entry
from .morai_handoff_region import run as grid_run

SETUP_CATALOG='rear_parking/reports/ppo_setup_v1/catalog/catalog.json'


def record_entry(catalog,target,output,case_index=27):
    """A genuine 2D rollout of the frozen PPO alone, with no path controller."""
    import numpy as np
    from .env import ParkingEnv,load_config
    from .hierarchy import FrozenRear
    spec=read_catalog(catalog)[target];grid=json.loads(Path(spec['handoff_grid']).read_text())
    if not 0<=case_index<len(grid['cases']):raise ValueError('Unknown entry case')
    root=Path(output)
    if root.exists():raise ValueError('Preserve rollouts: use a new output')
    root.mkdir(parents=True);c=load_config(spec['scene_config']);idx=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==target)
    env=ParkingEnv(c);rear=FrozenRear(spec['rear_model'],c);steps=[];count=rear.norm.obs_rms.count if rear.norm is not None else None
    options=dict(stage=3,bay_index=idx,state=grid['cases'][case_index]['state'],start_kind='explicit');seed=60100000+case_index
    try:
        obs,_=env.reset(seed=seed,options=options)
        while not env.done:
            cap=spec['speed_cap_mps'];action=rear.predict(obs).copy();action[1]=np.clip(action[1],-cap/env.c['max_speed'],cap/env.c['max_speed'])
            obs,reward,_,_,info=env.step(action)
            steps.append(dict(action=action.tolist(),state=info['state'],time=info['elapsed'],reward=reward,terms=info['reward_terms'],controller='ppo'))
        write_json(root/'trajectory.json',dict(format=1,config=c,seed=seed,options=options,initial=env.initial_state,steps=steps))
        result=dict(scope='Offline 2D frozen PPO only; no MORAI commands',target_id=target,setup_driving_decisions=0,ppo_decisions=len(steps),model_identity=rear.identity,
            speed_cap_mps=spec['speed_cap_mps'],
            normalization_unchanged=rear.norm is None or rear.norm.obs_rms.count==count,result={k:info[k] for k in ['reason','elapsed','position_error','angle_error','gear_switches','line_crossings']},command_transmission=False)
        write_json(root/'report.json',result);return result
    finally:env.close();rear.close()


def build(source,output,targets=None,speed_cap=.25):
    import math
    if not math.isfinite(speed_cap) or not 0<speed_cap<=.5:raise ValueError('Invalid tested speed cap')
    root=Path(output)
    if root.exists():raise ValueError('Use a new setup catalog directory')
    root.mkdir(parents=True);specs=read_catalog(source)
    if targets is not None:
        if set(targets)-set(specs):raise ValueError('Unknown target subset')
        specs={key:specs[key] for key in targets}
    result=dict(format=1,strategy='positioning_then_ppo',command_transmission=False,targets=[])
    for key,spec in specs.items():
        work=root/key;work.mkdir();seed=json.loads(Path(spec['bank']).read_text());seed['local_pose'][0]=6.
        seed['certificate']=dict(accepted=False,scope='Outside-bay candidate; independent finite policy check required')
        write_json(work/'seed_bank.json',seed)
        candidate=copy.deepcopy(spec);candidate.update(bank=str(work/'seed_bank.json'),control_strategy='positioning_then_ppo',approach_clearance_margin_m=.20,require_zero_paint=False,speed_cap_mps=speed_cap)
        (work/'seed_spec.yaml').write_text(yaml.safe_dump(candidate,sort_keys=False))
        selected=None;attempts=[]
        for tolerance in [.10,.04]:
            out=work/('grid_'+str(tolerance).replace('.','_'))
            try:
                tested=grid_run(work/'seed_spec.yaml',out,tolerance=tolerance,yaw_degrees=2.,speed_cap=speed_cap,max_failures=3);attempts.append(tested)
                if tested['accepted']:selected=entry(out/'connection_spec.yaml');break
            except (ValueError,RuntimeError) as exc:attempts.append(dict(error=str(exc)))
        item=selected or dict(target_id=key,accepted=False)
        item['outside_entry_tests']=attempts;result['targets'].append(item)
        write_json(root/'pending.json',result);(root/'pending.json').replace(root/'catalog.json')
        print(json.dumps(dict(target=key,accepted=item['accepted'],attempts=attempts)),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',default=DEFAULT_CATALOG);p.add_argument('--output',required=True)
    p.add_argument('--record-entry');p.add_argument('--catalog',default=SETUP_CATALOG);p.add_argument('--case-index',type=int,default=27);p.add_argument('--targets',nargs='+');p.add_argument('--speed-cap',type=float,default=.25);a=p.parse_args()
    if a.record_entry:print(json.dumps(record_entry(a.catalog,a.record_entry,a.output,a.case_index),indent=2))
    else:build(a.source,a.output,a.targets,a.speed_cap)


if __name__=='__main__':main()
