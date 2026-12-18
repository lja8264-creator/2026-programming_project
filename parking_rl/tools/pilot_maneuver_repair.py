"""Isolated PPO continuation from the development-selected repaired actor."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from parking_rl.env import load_config
from parking_rl.fresh_multimap_training import write_config
from parking_rl.learning import train,TrainingSession,write_json
from parking_rl.multimap_env import MultiMapParkingEnv


def main():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');p.add_argument('--steps',type=int,default=32768)
    p.add_argument('--replay-bank')
    a=p.parse_args();root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=False)
    c=load_config(Path(a.source)/'config.yaml')
    old=Path(c['training']['stability_guard']['extra_imitation']['dataset'])
    new=Path(a.source).parent/'training.npz'
    arrays=[]
    for path,share in [(old,.3),(new,.7)]:
        with np.load(path) as z:
            x,y,w=(z[k].copy()for k in ('observations','actions','sampling_weights'))
        arrays.append((x,y,w/w.sum()*share))
    dataset=root/'mixed_training.npz'
    np.savez_compressed(dataset,observations=np.concatenate([x[0]for x in arrays]),
        actions=np.concatenate([x[1]for x in arrays]),sampling_weights=np.concatenate([x[2]for x in arrays]))
    c['training']['stability_guard']['extra_imitation']=dict(dataset=str(dataset),sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),batch_fraction=.55)
    c['training'].update(seed=25112531,stop_file=str(root/'STOP'),checkpoint_every=8192)
    c['multimap_training']['maneuver_quality']=dict(position_tolerance_m=.18,yaw_tolerance_deg=1.,
        cycle_cost=1.,missed_stop_cost=4.,free_repeats=2)
    if a.replay_bank:
        bank=Path(a.replay_bank).resolve()
        c['multimap_training']['successful_start_replay']=dict(path=str(bank),
            sha256=hashlib.sha256(bank.read_bytes()).hexdigest(),probability=.3,position_m=.08,yaw_deg=2.)
    write_config(root/'config.yaml',c)
    session=TrainingSession()
    try:
        report=train(c,root/'training',a.steps,c['multimap_training']['entry_mix']['validation'],
                     Path(a.source),env_factory=MultiMapParkingEnv,session=session)
        write_json(root/'pilot_report.json',report)
    finally:session.close()


if __name__=='__main__':main()
