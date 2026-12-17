"""Measure a candidate handoff grid for the frozen adapted rear policy, offline."""
import argparse
import copy
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .geometry import rotation,wrap
from .hierarchy import FrozenRear,suffix
from .learning import write_json
from .morai_commission import verify_snapshot


def run(spec_path,output,tolerance=.12,yaw_degrees=None,speed_cap=None,max_failures=None):
    if not math.isfinite(tolerance) or not 0<tolerance<=.2:raise ValueError('Explicit bounded region required')
    if max_failures is not None and (type(max_failures) is not int or max_failures<1):raise ValueError('Positive integer max_failures required')
    root=Path(output)
    if root.exists():raise ValueError('Preserve grid evidence: use a new folder')
    root.mkdir(parents=True);spec=yaml.safe_load(Path(spec_path).read_text());verify_snapshot(Path(spec['rear_model']).parent)
    config=load_config(spec['scene_config']);parent=Path(spec['bank']);bank=copy.deepcopy(json.loads(parent.read_text()))
    if yaw_degrees is not None:
        if not math.isfinite(yaw_degrees) or not 0<yaw_degrees<=5:raise ValueError('Invalid yaw region')
        bank['yaw_tolerance_rad']=math.radians(yaw_degrees)
    if speed_cap is not None and (not math.isfinite(speed_cap) or not 0<speed_cap<=config['vehicle']['max_speed']):raise ValueError('Invalid tested speed cap')
    env=ParkingEnv(config);rear=FrozenRear(spec['rear_model'],config);rows=[]
    try:
        idx=next(i for i,b in enumerate(config['layout']['bays']) if b['id']==bank['target_id'])
        # Target geometry initialization must not sample the training start
        # distribution, which may exclude this explicitly requested bay.
        env.reset(seed=1,options=dict(stage=1,bay_index=idx,start_mode='curriculum'));center=env.goal[:2]+rotation(env.goal[2])@np.asarray(bank['local_pose'][:2]);yaw=wrap(env.goal[2]+bank['local_pose'][2])
        for dx,dy,da,gear in itertools.product([-tolerance,0.,tolerance],[-tolerance,0.,tolerance],[-bank['yaw_tolerance_rad'],0.,bank['yaw_tolerance_rad']],[-1,1]):
            xy=center+rotation(env.goal[2])@np.array([dx,dy]);state=dict(x=float(xy[0]),y=float(xy[1]),yaw=wrap(yaw+da),speed=0.,steer=0.,gear=gear)
            try:
                obs,_=env.reset(seed=60100000+len(rows),options=dict(stage=3,bay_index=idx,state=state))
                if speed_cap is None:_,_,info,_=suffix(env,obs,rear)
                else:
                    while not env.done:
                        action=rear.predict(obs).copy();action[1]=np.clip(action[1],-speed_cap/env.c['max_speed'],speed_cap/env.c['max_speed'])
                        obs,_,_,_,info=env.step(action)
                rows.append(dict(state=state,reason=info['reason'],lines=info['line_crossings']))
            except ValueError as exc:rows.append(dict(state=state,reason='invalid_start',error=str(exc)))
            if max_failures is not None and sum(r['reason']!='success' or r.get('lines',1)!=0 for r in rows)>=max_failures:break
        clean=sum(r['reason']=='success' and r.get('lines',1)==0 for r in rows)
        bank.update(position_tolerance_m=tolerance,rear_identity=rear.identity,
            certificate=dict(accepted=clean==54,clean_successes=clean,attempts=len(rows),scope='Finite surrogate-model rear-only grid, not MORAI or full approach certification'))
        write_json(root/'bank.json',bank)
        grid=dict(accepted=clean==54,clean_successes=clean,attempts=len(rows),cases=rows,rear_identity=rear.identity,vehicle_config=config['vehicle'],
            required_cases=54,stopped_early=len(rows)<54,
            source_bank_sha256=hashlib.sha256((root/'bank.json').read_bytes()).hexdigest(),parent_bank_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
            scene_sha256=hashlib.sha256(Path(spec['scene_config']).read_bytes()).hexdigest(),command_transmission=False,
            speed_cap_mps=speed_cap,
            scope='Finite grid only; does not guarantee all interior states, stopping transients, or actual MORAI')
        write_json(root/'grid.json',grid)
        if clean==54:
            updated=copy.deepcopy(spec);updated.update(bank=str(root/'bank.json'),handoff_grid=str(root/'grid.json'))
            if speed_cap is not None:updated['speed_cap_mps']=speed_cap
            (root/'connection_spec.yaml').write_text(yaml.safe_dump(updated,sort_keys=False))
        return dict(accepted=clean==54,clean_successes=clean,attempts=len(rows),position_tolerance_m=tolerance,yaw_degrees=yaw_degrees,speed_cap_mps=speed_cap)
    finally:env.close();rear.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--spec',required=True);p.add_argument('--output',required=True);p.add_argument('--tolerance',type=float,default=.12)
    p.add_argument('--yaw-degrees',type=float);p.add_argument('--speed-cap',type=float)
    a=p.parse_args();print(json.dumps(run(a.spec,a.output,a.tolerance,a.yaw_degrees,a.speed_cap),indent=2))


if __name__=='__main__':main()
