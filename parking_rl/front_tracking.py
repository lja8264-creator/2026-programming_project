"""Validated front-approach path -> measured stopped gate -> frozen rear policy.

Learning supplies bounded approach residuals only. Every rear-policy action is
executed as an ordinary physical step, preserving replay and timeout semantics.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import gymnasium as gym
import numpy as np
import yaml
from .env import load_config
from .geometry import rotation,wrap
from .parallel_planner import PlannedParallelReference
from .parallel_tracking import TrackingEnv,contract,evaluate,load_policy,continuous,canonical_pose
from .hierarchy import FrozenRear,HandoffGate
from .aisle_starts import valid_aisle_start,valid_start_distance
from .learning import write_json,fixed_cases


class FrontTrackingEnv(TrackingEnv):
    def __init__(self,config):
        super().__init__(config);self.h=config['front_handoff'];self.bank=json.loads(Path(self.h['bank']).read_text())
        if not self.bank.get('certificate',{}).get('accepted'):raise ValueError('Handoff region has not been validated')
        self.rear=FrozenRear(self.h['rear_model'],config)
        if self.bank['rear_identity']!=self.rear.identity:raise ValueError('Frozen rear policy differs from handoff certificate')
        self.gate=HandoffGate(self.bank,self.c);self.switched=False;self.handoff_time=None
        self.observation_space=gym.spaces.Box(-1.,1.,shape=(self.observation_space.shape[0]+1,),dtype=np.float32)
    def prepare(self,raw):
        if self.switched:
            self.raw=raw;self.reference=self.rear.predict(raw) if raw[25]>.5 else np.array([raw[7],0.],np.float32)
            self.phase='rear';self.item=copy.deepcopy(self.controller.segments[-1])
        else:super().prepare(raw)
    def observation(self):return np.r_[super().observation(),float(self.switched)].astype(np.float32)
    def potential(self,raw,item):return 0. if self.switched else super().potential(raw,item)
    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed);options=dict(options or {})
        index=next(i for i,b in enumerate(self.base.config['layout']['bays']) if b['id']==self.bank['target_id'])
        if 'bay_index' in options and options['bay_index']!=index:raise ValueError('Only the certified target is supported')
        if 'state' not in options:
            anchor=self.h['start_reference'];rules=self.h['start_variation'];turn=rotation(self.base.config['layout']['bays'][index]['yaw'])
            offset=turn@np.array([self.np_random.uniform(*rules['along_m']),self.np_random.uniform(*rules['lateral_m'])])
            options['state']=dict(anchor,x=anchor['x']+offset[0],y=anchor['y']+offset[1],
                yaw=wrap(anchor['yaw']+self.np_random.uniform(*rules['yaw_rad'])))
        # Explicit evaluation states cannot silently widen the certified path's coverage.
        anchor=self.h['start_reference'];state=options['state'];turn=rotation(self.base.config['layout']['bays'][index]['yaw'])
        local=(np.array([state['x']-anchor['x'],state['y']-anchor['y']]))@turn;rules=self.h['start_variation']
        values=[*local,wrap(state['yaw']-anchor['yaw'])]
        if any(not lo-1e-8<=x<=hi+1e-8 for x,(lo,hi) in zip(values,[rules['along_m'],rules['lateral_m'],rules['yaw_rad']])):
            raise ValueError('Start outside validated path coverage; replan and physically validate first')
        options.update(stage=3,bay_index=index,start_kind='aisle')
        raw,info=self.base.reset(seed=seed,options=options)
        if not valid_aisle_start(self.base.state,self.config) or not valid_start_distance(self.base.state,self.base.bay,self.config):
            raise ValueError('Front start must be in the aisle at the configured distance')
        if self.base.state.gear!=1 or self.base.state.speed!=0.:raise ValueError('Front approach starts stopped in D')
        self.side=1.;self.controller=PlannedParallelReference(self.c,self.plan,side=1.,decision_dt=self.base.sim['dt'])
        pose=canonical_pose(raw,1.);target=np.asarray(self.plan['initial'])
        forward=np.array([math.cos(target[2]),math.sin(target[2])])
        self.controller.segments[0]['direction']=1 if (target[:2]-pose[:2])@forward>=0 else -1
        self.finished=False;self.visited={0};self.switched=False;self.handoff_time=None;self.gate.reset();self.prepare(raw)
        return self.observation(),dict(info,tracking_phase=self.phase,segment_index=self.controller.index,handed_off=False,handoff_time=None)
    def step(self,action):
        old_rear=self.switched;obs,reward,t,u,info=super().step(action);event=False
        if not(t or u) and not self.switched:
            if self.gate.update(self.raw,info['target_id'],self.base.sim['dt']):
                self.switched=True;self.handoff_time=info['elapsed'];event=True;self.prepare(self.raw);obs=self.observation()
        extra=self.h['successful_connection_bonus'] if info['reason']=='success' and self.switched else 0.
        terms=dict(info['reward_terms'],connection_success=extra)
        info=dict(info,reward_terms=terms,handed_off=self.switched,handoff_event=event,handoff_time=self.handoff_time,
            phase='rear' if old_rear else 'approach',next_tracking_phase=self.phase,is_success=info['reason']=='success' and self.switched)
        return obs,float(reward+extra),t,u,info
    def close(self):super().close();self.rear.close()


def build(source,plan,bank,reference,output):
    root=Path(output).resolve()
    if root.exists():raise ValueError('Use a new configuration directory')
    c=load_config(source);root.mkdir(parents=True);c.pop('auto_training',None)
    p=json.loads(Path(plan).read_text());p['segments']=p['segments'][:3]
    # The prefix ends at the certified stopped setup pose; rear entry is NOT in this plan.
    (root/'approach_plan.json').write_text(json.dumps(p,indent=2));(root/'bank.json').write_bytes(Path(bank).read_bytes())
    data=json.loads(Path(reference).read_text());initial=data['initial'];c['training'].update(seed=6501,net_arch=[64,64],activation='tanh',curriculum=False)
    c['path_tracking']=dict(kind='front_handoff',plan=str(root/'approach_plan.json'),max_steer_residual_rad=.003,max_speed_residual_mps=.02,
        initial_policy_std=.15,path_distance_weight=2.,cross_track_weight=4.,path_angle_weight=1.,segment_bonus=.5,residual_penalty=.01,prefix_feedback=False,selection_strategy='best',min_creep_guard=True)
    rear=json.loads(Path(bank).read_text())['rear_identity']['bundle']
    c['front_handoff']=dict(bank=str(root/'bank.json'),rear_model=rear,start_reference=initial,
        start_variation=dict(along_m=[0.,.8],lateral_m=[-.005,.005],yaw_rad=[-.001,.001]),successful_connection_bonus=20.,
        scope='Single certified angled_10 setup; front-start distance near 9.8..10.7m with a straight positioning prefix. Wider lateral/headings need new plans.')
    c['simulation'].update(horizon=180.,stage=3,start_mode='aisle',maneuver_drivable=True)
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False));env=FrontTrackingEnv(c);cases=[]
    try:
        for i in range(8):
            options=dict(state=initial) if i==0 else None;_,info=env.reset(seed=101000000+i,options=options)
            cases.append(dict(name=f'front_setup_{i}',seed=101000000+i,stage=3,
                options=dict(state=info['initial_state'],bay_index=next(j for j,b in enumerate(c['layout']['bays']) if b['id']==info['target_id']),start_kind='aisle')))
        write_json(root/'validation.json',dict(split='validation',scope=c['front_handoff']['scope'],cases=cases))
    finally:env.close()
    return c


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build')
    for name in ['source','plan','bank','reference','output']:b.add_argument('--'+name,required=True)
    for name in ['baseline','train','evaluate']:
        q=sub.add_parser(name)
        for field in ['config','cases','output']:q.add_argument('--'+field,required=True)
        if name=='baseline':q.add_argument('--record')
        if name=='train':q.add_argument('--steps',type=int,default=4096);q.add_argument('--resume');q.add_argument('--baseline-report')
        if name=='evaluate':q.add_argument('--model',required=True);q.add_argument('--record')
    a=p.parse_args()
    if a.command=='build':build(a.source,a.plan,a.bank,a.reference,a.output);print('Built stopped front-path handoff experiment');return
    c=load_config(a.config);cases=fixed_cases(a.cases)
    if a.command=='train':continuous(c,a.output,cases,a.steps,a.resume,a.baseline_report)
    elif a.command=='evaluate':
        model,norm=load_policy(a.model,c)
        try:print(json.dumps(evaluate(c,cases,a.output,model,norm,a.record)['aggregate'],indent=2))
        finally:norm.close()
    else:print(json.dumps(evaluate(c,cases,a.output,record=a.record)['aggregate'],indent=2))


if __name__=='__main__':main()
