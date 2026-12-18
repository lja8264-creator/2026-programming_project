"""Fixed unseen terminal starts across the mapped selectable bays."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from parking_rl.env import load_config
from parking_rl.execution_model import ExecutionParkingEnv
from parking_rl.geometry import rotation
from parking_rl.learning import write_json
from parking_rl.parallel_evaluation import evaluate_bundle


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='rear_parking/runs/terminal_alignment_stable_20261110_01/model')
    parser.add_argument('--output',default='rear_parking/reports/terminal_goal_validation_01')
    a=parser.parse_args();out=Path(a.output);out.mkdir(exist_ok=False)
    config=load_config(Path(a.source)/'config.yaml');cases=[]
    env=ExecutionParkingEnv(config)
    try:
        for index,bay in enumerate(config['layout']['bays']):
            if bay['id'] not in config['direct_ppo']['target_ids']:continue
            goal=np.r_[np.array([bay['x'],bay['y']])-rotation(bay['yaw'])@[
                (config['vehicle']['front']-config['vehicle']['rear'])/2,0.],bay['yaw']]
            xy=goal[:2]+rotation(goal[2])@[-.7,.2]
            state=dict(x=float(xy[0]),y=float(xy[1]),yaw=float(goal[2]+.12),speed=0.,steer=0.,gear=-1)
            options=dict(state=state,bay_index=index,stage=3,start_kind='unseen_terminal_goal')
            try:env.reset(options=options)
            except ValueError as error:
                write_json(out/(bay['id']+'_invalid_start.json'),dict(options=options,error=str(error)));continue
            cases.append(dict(name='terminal_'+bay['id'],stage=3,seed=914000+index,options=options))
        # Archived measured bay-19 pose, not a claim about the current ego pose.
        folder=Path('rear_parking/reports/rviz_parking_6Wh4bU/selector')
        for f in sorted(folder.glob('click_*/active/live/latest.json'),key=lambda p:p.stat().st_mtime)[-1:]:
            d=json.loads(f.read_text());state=copy.deepcopy(d['observed']['training_state']);state.update(speed=0.,steer=0.,gear=-1)
            for i,delta in enumerate([-.06,0.,.06]):
                s=dict(state,x=state['x']+delta)
                options=dict(state=s,bay_index=next(i for i,b in enumerate(config['layout']['bays']) if b['id']=='bay_19'),stage=3,start_kind='archived_bay19')
                try:env.reset(options=options)
                except ValueError:continue
                cases.append(dict(name=f'archived_bay19_{i}',stage=3,seed=914100+i,options=options))
    finally:env.close()
    write_json(out/'manifest.json',dict(split='held_out',cases=cases))
    result=evaluate_bundle(a.source,config,cases,workers=2,env_factory=ExecutionParkingEnv,
        progress_file=out/'progress.json',record=out/'trajectories')
    write_json(out/'result.json',result);print(result['aggregate'],flush=True)
