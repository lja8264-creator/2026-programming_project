"""Offline measured-response approach trial, then frozen rear policy.

Explicit known path and empirical stopping proxy. This is neither a newly
trained approach policy nor an active MORAI driver. No ROS or sockets.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .geometry import rotation,wrap
from .hierarchy import FrozenRear,HandoffGate
from .learning import fixed_cases,summarize,write_json
from .morai_commission import verify_snapshot
from .parallel_planner import PlannedParallelReference


def validate_start(state,start_contract,bay_yaw,target_id):
    h=start_contract['front_handoff'];anchor=h['start_reference'];rules=h['start_variation']
    local=(np.array([state['x']-anchor['x'],state['y']-anchor['y']]))@rotation(bay_yaw)
    values=[*local,wrap(state['yaw']-anchor['yaw'])]
    if target_id!='angled_10' or any(not lo-1e-8<=v<=hi+1e-8 for v,(lo,hi) in
        zip(values,[rules['along_m'],rules['lateral_m'],rules['yaw_rad']])):
        raise ValueError('Start outside checked front path coverage; replan first')
    if state['gear']!=1 or abs(state['speed'])>1e-9 or abs(state['steer'])>1e-9:
        raise ValueError('Front probe starts stopped, centered, in D')


def run(spec_path,output,record=None):
    spec=yaml.safe_load(Path(spec_path).read_text());verify_snapshot(Path(spec['rear_model']).parent)
    c=load_config(spec['scene_config']);start_config=load_config(spec['start_contract'])
    if c['vehicle'].get('longitudinal_model')!='second_order_v1':raise ValueError('This experiment requires the response surrogate')
    if c['simulation']['dt']!=.5:raise ValueError('Stopping proxy tested at 0.5s decisions only')
    gain=float(spec['stopping_proxy_gain']);speed=float(spec['reference_speed_mps'])
    if not math.isfinite(gain) or gain<=0 or not math.isfinite(speed) or not .05<speed<=.4:raise ValueError('Invalid trial controller parameters')
    grid=json.loads(Path(spec['handoff_grid']).read_text())
    if grid['attempts']!=54 or grid['clean_successes']!=54:raise ValueError('Rear region grid failed')
    bank=json.loads(Path(spec['bank']).read_text());plan=json.loads(Path(spec['plan']).read_text())
    if grid.get('scene_sha256')!=hashlib.sha256(Path(spec['scene_config']).read_bytes()).hexdigest() or grid.get('source_bank_sha256')!=hashlib.sha256(Path(spec['bank']).read_bytes()).hexdigest():
        raise ValueError('Grid scene or handoff bank differs')
    env=ParkingEnv(c);rear=FrozenRear(spec['rear_model'],c);rows=[]
    try:
        if grid.get('rear_identity')!=rear.identity or grid.get('vehicle_config')!=c['vehicle']:
            raise ValueError('Grid rear policy or physical dynamics differs')
        for case in fixed_cases(spec['cases']):
            idx=case['options']['bay_index'];bay=c['layout']['bays'][idx]
            validate_start(case['options']['state'],start_config,bay['yaw'],bay['id'])
            obs,info=env.reset(seed=case['seed'],options=case['options']|dict(stage=3))
            # Only the follower's braking-distance calculation changes. The
            # physical simulator and learned rear model keep their own parameters.
            controller_vehicle=copy.deepcopy(env.c);controller_vehicle['speed_gain']=gain
            ref=PlannedParallelReference(controller_vehicle,plan,speed=speed,decision_dt=env.sim['dt'])
            pose=-(np.asarray(obs[:2],float)*12.)@rotation(math.atan2(float(obs[2]),float(obs[3])))
            target=np.asarray(plan['initial']);axis=np.array([math.cos(target[2]),math.sin(target[2])])
            ref.segments[0]['direction']=1 if (target[:2]-pose)@axis>=0 else -1
            gate=HandoffGate(bank,env.c);switched=False;handoff_time=None;trace=[];total=0.
            while not env.done:
                action=rear.predict(obs) if switched else ref.predict(obs)[0]
                obs,reward,t,u,info=env.step(action);total+=reward
                trace.append(dict(action=action.tolist(),state=info['state'],time=info['elapsed'],reward=reward,terms=info['reward_terms']))
                if not switched and not(t or u) and gate.update(obs,info['target_id'],env.sim['dt']):
                    switched=True;handoff_time=info['elapsed']
            rows.append(dict(case=case['name'],reward=total,handed_off=switched,handoff_time=handoff_time,
                **{k:info[k] for k in ['reason','position_error','angle_error','elapsed','gear_switches','line_contact_seconds','line_crossings','center_error_m']}))
            if record:write_json(Path(record)/(case['name']+'.json'),dict(format=1,config=c,seed=case['seed'],
                options=case['options']|dict(stage=3),initial=env.initial_state,steps=trace,controller='Explicit offline path with empirical stopping proxy then frozen adapted rear policy'))
        result=dict(scope='Offline static-map controller development validation, not MORAI or independent final test; no neural residual policy used',
            active_ready=False,command_transmission=False,spec=spec,
            input_sha256={k:hashlib.sha256(Path(spec[k]).read_bytes()).hexdigest() for k in ['scene_config','start_contract','bank','plan','handoff_grid','cases']},
            rear_identity=rear.identity,aggregate=summarize(rows),handoffs=sum(r['handed_off'] for r in rows),episodes=rows)
        write_json(output,result);return result
    finally:env.close();rear.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True);p.add_argument('--output',required=True);p.add_argument('--record')
    a=p.parse_args();r=run(a.spec,a.output,a.record);print(json.dumps(dict(aggregate=r['aggregate'],handoffs=r['handoffs']),indent=2))


if __name__=='__main__':main()
