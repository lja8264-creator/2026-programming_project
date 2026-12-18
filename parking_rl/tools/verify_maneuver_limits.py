"""Replay verified stored commands with the new Gym-only excursion rule."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from parking_rl.env import ParkingEnv,load_config


def replay(job):
    config,row,actions=job
    env=ParkingEnv(config)
    try:
        env.reset(seed=row['seed'],options=row['options'])
        cost=excess=0.
        for i,action in enumerate(actions):
            _,_,term,trunc,info=env.step(action)
            cost+=info['reward_terms']['maneuver_excursion']
            excess=max(excess,info['maneuver_excess_m'])
            if term or trunc:
                if i!=len(actions)-1:raise ValueError('Verified trajectory ended early')
                break
        if info['reason']!='success' or info['line_crossings']!=0:
            raise ValueError('Verified trajectory no longer succeeds')
        if abs(cost)>1e-7:raise ValueError('Successful demonstration receives excursion penalty')
        return dict(id=row['id'],split=row['split'],target=info['target_id'],maximum_excess_m=excess,excursion_cost=cost)
    finally:env.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True)
    p.add_argument('--datasets',nargs='+',required=True);p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    config=load_config(a.config);jobs=[]
    for directory in map(Path,a.datasets):
        metadata=json.loads((directory/'dataset.json').read_text())
        for split in ['train','dev']:
            path=directory/(split+'.npz')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==metadata['splits'][split]['sha256']
            with np.load(path)as data:
                for row in metadata['episodes']:
                    if row['split']==split:
                        actions=data['actions'][data['episode_ids']==row['npz_episode_id']]
                        jobs.append((config,row,actions))
    with ProcessPoolExecutor(max_workers=a.workers)as pool:rows=list(pool.map(replay,jobs))
    report=dict(verified=len(rows),all_clean_success=True,all_excursion_costs_zero=True,
        teacher_at_replay=False,commands_sent=False,rows=rows)
    Path(a.output).write_text(json.dumps(report,indent=2)+'\n')
    print({k:v for k,v in report.items()if k!='rows'})


if __name__=='__main__':main()
