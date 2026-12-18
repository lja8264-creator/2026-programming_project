#!/usr/bin/env python3
"""Measure untrained PPO exploration in vehicle coordinates for the v2 controller."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from parking_rl.env import load_config,ParkingEnv
from parking_rl.geometry import rotation


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',default='rear_parking/configs/auto_parking_paint_v2.yaml')
    parser.add_argument('--output',default='rear_parking/reports/v2_exploration.json');args=parser.parse_args()
    c=load_config(args.config);c['simulation']['aisle_start'].update(c['auto_training']['profiles'][0]['aisle_start'])
    torch.set_num_threads(1);e=ParkingEnv(c)
    model=PPO('MlpPolicy',e,seed=102,n_steps=32,batch_size=32,device='cpu',policy_kwargs=dict(net_arch=[64,64]))
    records=[];stream=[]
    try:
        for seed in range(48):
            obs,_=e.reset(seed=800000+seed);action,_=model.predict(obs,deterministic=False);distance=0.
            for _ in range(4):
                before=e.state.pose().copy();obs,_,term,trunc,info=e.step(action)
                distance+=float((e.state.pose()[:2]-before[:2])@rotation(before[2])[:,0])
                if term or trunc:break
            records.append(dict(action=action.tolist(),signed_vehicle_travel_m=distance,steer_rad=e.state.steer,gear=e.state.gear))
        for episode in range(4):
            obs,_=e.reset(seed=900000+episode)
            for _ in range(80):
                before=e.state.pose().copy();action,_=model.predict(obs,deterministic=False)
                obs,_,term,trunc,info=e.step(action)
                distance=float((e.state.pose()[:2]-before[:2])@rotation(before[2])[:,0])
                stream.append(dict(action=action.tolist(),signed_vehicle_travel_m=distance))
                if term or trunc:break
    finally:e.close()
    a=np.array([r['action'] for r in records]);distance=np.array([r['signed_vehicle_travel_m'] for r in records])
    report=dict(scope='Untrained stochastic policy; each sampled command held for 2 seconds',samples=48,
                command_forward=int(sum(a[:,1]>.1)),command_reverse=int(sum(a[:,1]<-.1)),
                actual_forward=int(sum(distance>.05)),actual_reverse=int(sum(distance<-.05)),
                actual_left=int(sum(r['steer_rad']>.05 for r in records)),actual_right=int(sum(r['steer_rad']<-.05 for r in records)),
                action_std=a.std(axis=0).tolist(),records=records)
    distances=np.array([row['signed_vehicle_travel_m'] for row in stream])
    report['continuous_half_second_decisions']=dict(steps=len(stream),
        actual_forward_steps=int(sum(distances>.01)),actual_reverse_steps=int(sum(distances<-.01)),
        forward_travel_m=float(distances[distances>0].sum()),reverse_travel_m=float(-distances[distances<0].sum()))
    Path(args.output).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))


if __name__=='__main__':main()
