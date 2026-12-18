#!/usr/bin/env python3
"""Compare before/after policy signals on validation, without extra training."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from parking_rl.env import ParkingEnv,load_config
from parking_rl.learning import load_policy,write_json,fixed_cases


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--config',default='rear_parking/configs/default.yaml');p.add_argument('--output',default='rear_parking/reports/diagnosis.json');a=p.parse_args()
    config=load_config(a.config);torch.set_num_threads(1);result={}
    case=fixed_cases('rear_parking/configs/validation.json')[0]
    for name in ('initial','final'):
        model,norm=load_policy(Path(a.run)/name,config);e=ParkingEnv(config)
        obs,info=e.reset(seed=case['seed'],options=case['options']|{'stage':1})
        minimum=info['position_error'];signals=[]
        for i in range(500):
            x=norm.normalize_obs(obs.copy()) if norm else obs
            action,_=model.predict(x,deterministic=True)
            obs,r,t,tr,info=e.step(action);minimum=min(minimum,info['position_error'])
            if i%25==0 or t or tr:signals.append(dict(step=i,action=action.tolist(),position_error=info['position_error'],angle_error=info['angle_error'],state=info['state'],reason=info['reason']))
            if t or tr:break
        result[name]=dict(minimum_position_error=minimum,final=info,signals=signals)
        e.close()
        if norm:norm.close()
    # A deterministic straight-line command proves reachable stop/gear/success
    # mechanics, not learned policy success or general planner performance.
    e=ParkingEnv(config);obs,info=e.reset(seed=12,options={'state':dict(x=.155)})
    for i in range(500):
        error=e.state.x-e.goal[0]
        target=-min(.6,max(0.,error*.8)) if error>.08 else 0.
        obs,r,t,tr,info=e.step([0,target/e.c['max_speed']])
        if t or tr:break
    result['straight_reverse_sanity']=info;e.close()
    write_json(a.output,result)
    print(json.dumps({name:dict(minimum_position_error=v['minimum_position_error'],final_reason=v['final']['reason'],final_position_error=v['final']['position_error']) for name,v in result.items() if name!='straight_reverse_sanity'},indent=2))
    print('Straight reverse mechanics:',info['reason'])


if __name__=='__main__':main()
