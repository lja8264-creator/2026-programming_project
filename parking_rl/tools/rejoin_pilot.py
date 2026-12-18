"""Offline rear-parking TRACK/RECOVERY pilot. Fixed evaluation seeds are disjoint."""
import argparse
import json
from pathlib import Path
import cv2
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from morai_camera.parking_grid import ParkingGrid, ParkingVehicle
from morai_camera.parking_planner import ParkingFollower, hybrid_parking
from morai_camera.parking_rejoin import Rejoin, RecoveryActor
from parking_rl.env import ParkingEnv, load_config

ROOT=Path(__file__).resolve().parents[2]


class Pilot(gym.Env):
    def __init__(self, baseline=False):
        cfg=load_config(ROOT/'rear_parking/configs/example.yaml')
        self.vehicle=ParkingVehicle(**json.loads((ROOT/'config/auto_parking.json').read_text())['vehicle'])
        self.weights=json.loads((ROOT/'rear_parking/configs/rejoin_smoke.json').read_text())
        cfg['simulation'].update(dt=.25,horizon=30.)
        # Synthetic narrow bay between adjacent parked vehicles.
        cfg['layout']['obstacles']=[dict(x=0.,y=y,depth=4.6,width=1.82,yaw=0.) for y in (-2.7,2.7)]
        self.env=ParkingEnv(cfg)
        self.baseline=baseline
        self.recovery_decisions=0
        self.observation_space=gym.spaces.Box(-1.,1.,(28,),dtype=np.float32)
        self.action_space=gym.spaces.Box(-1.,1.,(2,),dtype=np.float32)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        self.disturbed=(options or {}).get('disturbed',self.np_random.random()<self.weights['recovery_probability'])
        side=self.np_random.choice([-1.,1.])
        nominal=np.array([2.3+self.np_random.uniform(-.15,.15),0.,0.])
        pose=nominal.copy()
        if self.disturbed:
            pose[1]=side*self.np_random.uniform(.22,.30)
            pose[2]=-side*self.np_random.uniform(.15,.25)
        self.env.reset(seed=seed,options=dict(stage=1,bay_index=0,state=dict(x=pose[0],y=pose[1],yaw=pose[2],gear=-1)))
        self.grid=ParkingGrid(np.zeros((200,240),np.int8),[-12,-10],.1,0.,1)
        for polygon in self.env.obstacles:
            cv2.fillPoly(self.grid.data,[self.grid.pixels(polygon)],100)
        if not self.grid.pose_clear(pose,self.vehicle):
            raise ValueError('Pilot perturbation starts without clearance')
        path=hybrid_parking(nominal,self.env.goal,self.grid,self.vehicle)
        if path is None: raise RuntimeError('Synthetic nominal route unavailable')
        self.monitor=Rejoin(path,self.vehicle)
        self.follow=ParkingFollower(path,self.vehicle,ordered=not self.baseline)
        self.cmd=self.follow.command(pose,0.,2,0.)
        return self.obs(),{}

    def obs(self):
        state=self.env.state
        return self.monitor.observation(state.pose(),state.speed,2 if state.gear==-1 else 4,self.grid)

    def step(self,action):
        e=self.env; s=e.state; gear=2 if s.gear==-1 else 4
        cmd=self.cmd
        if self.monitor.recovery and not self.baseline:
            self.recovery_decisions+=1
            cmd=self.monitor.command(action,s.pose(),s.speed,gear,self.grid)
        elif self.monitor.track_threat and not self.baseline:
            cmd=dict(cmd,speed_mps=0.,gear=gear)
        direction=-1 if cmd['gear']==2 else 1
        velocity=direction*cmd['speed_mps']
        if cmd['gear'] in (2,4) and gear!=cmd['gear'] and abs(s.speed)<.03:
            velocity=direction*.011  # actuator shift request while stationary
        before=e.elapsed
        _,_,term,trunc,info=e.step([cmd['steering_rad']/e.c['max_steer'],velocity/e.c['max_speed']])
        s=e.state;gear=2 if s.gear==-1 else 4
        self.cmd=self.follow.command(s.pose(),s.speed,gear,e.elapsed)
        dt=e.elapsed-before
        was_recovery=self.monitor.recovery
        progress,gain,lateral,yaw,blocked=self.monitor.update(s.pose(),self.cmd,self.grid,dt)
        if not self.baseline:
            self.follow.index=self.monitor.index
        w=self.weights
        reward=w['time_rate']*dt+w['recovery']*gain
        if not was_recovery and not self.monitor.recovery:
            reward+=w['progress']*progress+dt*(w['lateral_rate']*max(0,lateral-.15)+w['yaw_rate']*max(0,yaw-.1))
        if blocked or (not self.baseline and self.monitor.age>=15 and self.monitor.recovery):
            if not(term or trunc):
                trunc=True;info['reason']='path_blocked' if blocked else 'recovery_timeout'
        if term or trunc:
            reward+=w.get(info['reason'],w['timeout'])
        return self.obs(),reward,term,trunc,info


def evaluate(model,baseline,first_seed=10001):
    env=Pilot(baseline)
    counts={}
    for kind in ('normal','recovery'):
        outcomes=[]
        for seed in range(first_seed,first_seed+4):
            obs,_=env.reset(seed=seed,options={'disturbed':kind=='recovery'})
            while True:
                action=model.predict(obs,deterministic=True)[0] if model else np.zeros(2)
                obs,_,term,trunc,info=env.step(action)
                if term or trunc:
                    outcomes.append(info['reason']);break
        counts[kind]=outcomes
    env.close()
    return counts


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--evaluate',action='store_true')
    args=parser.parse_args(); out=args.output
    if args.evaluate:
        print(evaluate(PPO.load(out/'best'),False,20001));return
    out.mkdir(parents=True,exist_ok=False)
    import torch
    torch.set_num_threads(1)
    env=Pilot()
    model=PPO('MlpPolicy',env,seed=103,n_steps=32,batch_size=16,n_epochs=2,device='cpu')
    report={'baseline':evaluate(None,True),'candidates':[]}
    best=-1
    for step in (128,256):
        model.learn(128,reset_num_timesteps=False)
        counts=evaluate(model,False)
        report['candidates'].append(dict(steps=step,outcomes=counts))
        successes=sum(rows.count('success') for rows in counts.values())
        if successes>best:
            best=successes;model.save(out/'best')
            layers=[layer for layer in model.policy.mlp_extractor.policy_net if isinstance(layer,torch.nn.Linear)]+[model.policy.action_net]
            arrays={}
            for i,layer in enumerate(layers):
                arrays[f'w{i}']=layer.weight.detach().numpy()
                arrays[f'b{i}']=layer.bias.detach().numpy()
            v=env.vehicle
            np.savez(out/'actor.npz',vehicle=[v.wheelbase,v.front,v.rear,v.half_width,v.max_steer],**arrays)
            obs,_=env.reset(seed=407)
            np.testing.assert_allclose(RecoveryActor(out/'actor.npz',v)(obs),model.predict(obs,deterministic=True)[0],atol=1e-6)
    report['training_recovery_decisions']=env.recovery_decisions
    report['held_out']={'baseline':evaluate(None,True,20001),
                        'selected':evaluate(PPO.load(out/'best'),False,20001)}
    (out/'evaluation.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    main()
