"""Frozen-policy control A/B probe; never modifies the active learner or weights."""
import argparse
import math
from pathlib import Path
import time
import numpy as np
import torch
from .env import load_config
from .learning import load_policy,evaluate,fixed_cases,write_json
from .geometry import rotation


def filtered_action(action,max_speed,gear,mode,threshold):
    result=np.asarray(action,np.float32).copy()
    if mode not in ('original','stop_band','shift_band'):raise ValueError('Unknown filter')
    if not math.isfinite(threshold) or not 0<=threshold<max_speed:raise ValueError('Invalid experimental threshold')
    speed=float(result[1])*max_speed
    if abs(speed)<threshold and (mode=='stop_band' or mode=='shift_band' and speed*gear<0):result[1]=0.
    return result


class ProbePolicy:
    def __init__(self,model,norm,max_speed,mode,threshold):
        self.model=model;self.norm=norm;self.max_speed=max_speed;self.mode=mode;self.threshold=threshold
        self.policy=model.policy

    def predict(self,observation,deterministic=True):
        action,state=self.model.predict(observation,deterministic=deterministic)
        raw=self.norm.unnormalize_obs(observation) if self.norm is not None else observation
        gear=1 if float(raw[8])>0 else -1
        return filtered_action(action,self.max_speed,gear,self.mode,self.threshold),state


class ReferencePolicy:
    """Analytic reference for short, nearly aligned starts; not a learned policy."""
    def __init__(self,model,norm,vehicle,stop_position=.08,stop_angle=.015,min_creep_speed=.12,approach_gain=.8):
        self.policy=model.policy;self.norm=norm;self.vehicle=vehicle
        self.stop_position=stop_position;self.stop_angle=stop_angle
        self.min_creep_speed=min_creep_speed;self.approach_gain=approach_gain

    def predict(self,observation,deterministic=True):
        raw=self.norm.unnormalize_obs(observation) if self.norm is not None else observation
        relative=np.asarray(raw[:2])*12.;difference=math.atan2(float(raw[2]),float(raw[3]))
        x,y=-relative@rotation(difference);heading=-difference
        gear=1 if raw[8]>0 else -1
        if np.linalg.norm(relative)<self.stop_position and abs(heading)<self.stop_angle:
            speed=0. if gear==-1 else -.2
        else:speed=-math.copysign(min(.8,max(self.min_creep_speed,self.approach_gain*abs(x))),x)
        steer=0. if speed==0 else -np.sign(speed)*3.*heading-1.5*y
        return np.clip([steer/self.vehicle['max_steer'],speed/self.vehicle['max_speed']],-1.,1.).astype(np.float32),None


def selected_cases(cases):
    selected=[]
    for stage in (1,2):
        group=[case for case in cases if case['stage']==stage]
        if group:selected.extend([group[0]]+([group[-1]] if len(group)>1 else []))
    for gear in (-1,1):
        group=[case for case in cases if case['stage']==3 and case['options']['state']['gear']==gear]
        if group:selected.extend([group[0]]+([group[len(group)//2]] if len(group)>1 else []))
    return selected


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--model',required=True)
    parser.add_argument('--cases',default='rear_parking/configs/validation_paint_v2_profile_0.json')
    parser.add_argument('--output',required=True);parser.add_argument('--reference-only',action='store_true');args=parser.parse_args()
    output=Path(args.output)
    if output.exists():raise ValueError('Use a new probe output directory')
    output.mkdir(parents=True);config=load_config(Path(args.model)/'config.yaml')
    model,norm=load_policy(args.model,config);cases=selected_cases(fixed_cases(args.cases))
    before={key:value.clone() for key,value in model.policy.state_dict().items()}
    count=norm.obs_rms.count if norm is not None else None
    report=dict(scope='Small fixed validation subset; no learning or general success claim',model=args.model,
                cases=[case['name'] for case in cases],source='truth',deterministic=True,
                applied_to_active_training=False,variants=[])
    variants=[('original','original',0.),('stop_005','stop_band',.05),('stop_010','stop_band',.1),
              ('stop_015','stop_band',.15),('shift_020','shift_band',.2)]
    if args.reference_only:
        variants=[('analytic_reference_not_rl','reference',0.)]
        report['scope']='Analytic reference on small nearly-aligned validation subset; NOT RL learning progress'
    try:
        for name,mode,threshold in variants:
            begin=time.perf_counter()
            policy=ReferencePolicy(model,norm,config['vehicle']) if mode=='reference' else ProbePolicy(model,norm,config['vehicle']['max_speed'],mode,threshold)
            result=evaluate(policy,config,cases,norm,stage_limit=3,deterministic=True,record=output/'trajectories'/name)
            row=dict(name=name,mode=mode,threshold_mps=threshold,wall_seconds=time.perf_counter()-begin,result=result)
            report['variants'].append(row);write_json(output/'comparison.json',report)
            print(name,{key:result['aggregate'][key] for key in ('success_rate','mean_gear_switches','mean_position_error')},flush=True)
        assert all(torch.equal(value,model.policy.state_dict()[key]) for key,value in before.items())
        assert norm is None or norm.obs_rms.count==count
        report['weights_and_normalization_unchanged']=True;write_json(output/'comparison.json',report)
    finally:
        if norm is not None:norm.close()


if __name__=='__main__':main()
