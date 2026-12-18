"""Replay stored actions without the teacher; verify geometry, input and reward."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from parking_rl.env import ParkingEnv,load_config
from parking_rl.geometry import intersects,box
from parking_rl.model import footprint


def verify_one(job):
    config,row,x,actions,rewards=job;env=ParkingEnv(config)
    try:
        obs,info=env.reset(seed=row['seed'],options=row['options'])
        outside=not intersects(footprint(env.state,env.c),box(env.bay))
        if row['scope']=='whole_maneuver'and not outside:raise ValueError('Whole-parking episode starts inside bay')
        error=reward_error=0.
        for i,action in enumerate(actions):
            error=max(error,float(np.max(np.abs(obs-x[i]))))
            obs,r,term,trunc,info=env.step(action);reward_error=max(reward_error,abs(r-float(rewards[i])))
            if term or trunc:
                if i!=len(actions)-1:raise ValueError('Stored episode continues after termination')
        if error>1e-6 or reward_error>1e-4 or info['reason']!='success'or info['line_crossings']!=0:
            raise ValueError('Stored demonstration replay differs or fails')
        return dict(id=row['id'],split=row['split'],scope=row['scope'],target=row['target'],
            initial_outside_bay=outside,reason=info['reason'],line_crossings=info['line_crossings'],
            observation_error=error,reward_error=reward_error)
    finally:env.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',required=True);a=p.parse_args()
    root=Path(a.project);c=load_config(root/'config.yaml');description=json.loads((root/'combined/dataset.json').read_text());jobs=[]
    for split in ['train','dev']:
        path=root/'combined'/(split+'.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest()==description['splits'][split]['sha256']
        with np.load(path)as data:
            for row in description['episodes']:
                if row['split']!=split:continue
                mask=data['episode_ids']==row['npz_episode_id']
                jobs.append((c,row,data['observations'][mask],data['actions'][mask],data['rewards'][mask]))
    with ProcessPoolExecutor(max_workers=4)as pool:rows=list(pool.map(verify_one,jobs))
    report=dict(verified=len(rows),whole_parking=sum(r['scope']=='whole_maneuver'for r in rows),
        partial_alignment=sum(r['scope']=='final_alignment'for r in rows),rows=rows)
    (root/'independent_replay.json').write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items()if k!='rows'})


if __name__=='__main__':main()
