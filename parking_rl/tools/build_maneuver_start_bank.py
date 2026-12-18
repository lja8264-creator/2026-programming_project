"""Use diverse intermediate states as PPO resets, with no teacher actions."""
import argparse
import json
from pathlib import Path
import numpy as np
from parking_rl.env import load_config
from parking_rl.multimap_env import MultiMapParkingEnv
from parking_rl.geometry import rotation,wrap
from parking_rl.learning import write_json
from parking_rl.study_sampling import pose_key


def main():
    p=argparse.ArgumentParser();p.add_argument('config');p.add_argument('output');p.add_argument('collections',nargs='+')
    a=p.parse_args();env=MultiMapParkingEnv(load_config(a.config));rows=[];seen=set()
    for collection in a.collections:
        path=Path(collection);reports={r['seed']:r for r in json.loads((path/'report.json').read_text())}
        with np.load(path/'train.npz')as z:xs=z['observations'];ids=z['episode_ids']
        for identifier in np.unique(ids):
            report=reports[int(identifier)]
            if report['mode']=='stop':continue
            if report.get('style')!='parallel' and report['mode'] not in ('lateral','docking','turning_stop','on_policy_docking','on_policy_planned_docking'):continue
            key=report['options']['map_key'];env._install_map(key)
            assert env.entries[key]['split']=='train'
            index=next(i for i,b in enumerate(env.config['layout']['bays'])if b['id']==report['target'])
            bay=env.config['layout']['bays'][index]
            goal=np.array([bay['x'],bay['y']])-rotation(bay['yaw'])@[(env.c['front']-env.c['rear'])/2,0.]
            for x in xs[ids==identifier][::4]:
                yaw=wrap(bay['yaw']-float(np.arctan2(x[2],x[3])))
                xy=goal-rotation(yaw)@(x[:2]*12.)
                if abs(x[8])<.5:continue
                state=dict(x=float(xy[0]),y=float(xy[1]),yaw=yaw,speed=float(x[6]*env.c['max_speed']),
                           steer=float(x[7]*env.c['max_steer']),gear=int(np.sign(x[8])))
                row=dict(stage=3,map_key=key,bay_index=index,start_kind='maneuver_replay',randomize_guard=True,state=state)
                token=(key,pose_key(row))
                if token in seen:continue
                try:env.reset(seed=int(identifier),options=row)
                except ValueError:continue
                # A moving car in a valid parking pose still needs to brake.
                # Keep these states; exclude only already-finished geometry.
                if env.parking_geometry() or env.line_active:continue
                seen.add(token);rows.append(row)
    env.close()
    if not rows:raise ValueError('No valid unfinished replay states')
    write_json(a.output,rows)
    print('Validated intermediate training starts',len(rows),'across',len({r['map_key']for r in rows}),'training maps',flush=True)


if __name__=='__main__':main()
