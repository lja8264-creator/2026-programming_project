"""Offline teacher search through actual configured Gym dynamics; no ROS/UDP."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy
import json
from pathlib import Path
from parking_rl.env import load_config
from parking_rl.parallel_transfer import ParallelExpert,inherited_start,replay_expert


def trial(config,recipe):
    expert=ParallelExpert(config['parallel_transfer']['teacher_bundle'],config)
    reset=expert.reset
    def configured_reset(*args,**kwargs):
        reset(*args,**kwargs)
        expert.controller.f.update(recipe['feedback'])
    expert.reset=configured_reset
    row=copy.deepcopy(recipe)
    try:
        options=inherited_start(config,recipe['target'],expert.plan,-1,dx=recipe['dx'],start_index=recipe['index'])
        result,x,y,r=replay_expert(expert,config,options,-1,recipe['speed'],19420000+recipe['id'],start_index=recipe['index'])
        row.update(result);row['options']=options
        row['terminal_phase']=expert.controller.phase;row['terminal_index']=expert.controller.index
    except ValueError as error:row['error']=str(error)
    finally:expert.close()
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();c=load_config(a.config);out=Path(a.output)
    if out.exists():raise ValueError('Preserve pilots: choose a new output')
    recipes=[]
    settings=[(.18,'heading',0.,0.),(.20,'heading',0.,0.),(.22,'heading',0.,0.),
              (.20,'position',.3,.2),(.20,'position',.8,.5),(.25,'position',1.2,.8)]
    for target,dx,index in [('bay_26',.035,0),('bay_29',.025,3)]:
        for speed,mode,heading,cross in settings:
            recipes.append(dict(id=len(recipes),target=target,dx=dx,index=index,speed=speed,
                feedback=dict(progress_mode=mode,heading_gain=heading,cross_track_gain=cross)))
    rows=[]
    with ProcessPoolExecutor(max_workers=4)as pool:
        jobs=[pool.submit(trial,c,r)for r in recipes]
        for job in as_completed(jobs):
            row=job.result();rows.append(row);out.write_text(json.dumps(rows,indent=2)+'\n')
            print(json.dumps({k:v for k,v in row.items()if k!='options'}),flush=True)


if __name__=='__main__':main()
