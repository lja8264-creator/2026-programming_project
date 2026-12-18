"""Short real PPO continuation, with separate speed and retention assessment."""
import argparse
import copy
import json
from pathlib import Path
from parking_rl.env import load_config
from parking_rl.auto_train import apply_profile
from parking_rl.direct_ppo import DirectParkingEnv
from parking_rl.learning import train
from parking_rl.parking_recovery import assess


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',required=True);p.add_argument('--source',required=True)
    p.add_argument('--output',required=True);p.add_argument('--rounds',type=int,default=2)
    a=p.parse_args();out=Path(a.output).resolve()
    if out.exists():raise ValueError('Use a new PPO trial output')
    out.mkdir(parents=True);base=load_config(Path(a.project)/'config.yaml')
    source=Path(a.source).resolve();clock=json.loads((source/'metadata.json').read_text())['timesteps']
    for number in range(1,a.rounds+1):
        c=copy.deepcopy(base);apply_profile(c,c['auto_training']['profiles'][1]);c.pop('auto_training')
        c['training'].update(num_envs=8,evaluation_workers=8,seed=20261115+number*101,
            stop_file=str(out/'STOP'),eval_every=1000000,checkpoint_every=1000000,
            resume_timestep_floor=clock)
        c['direct_ppo']['scenario_round_offset']=clock//4096
        run=out/('round_'+str(number).zfill(3))
        benchmark=train(c,run,4096,'rear_parking/runs/parallel_active_learning_20261113/project/validation_whole.json',source,env_factory=DirectParkingEnv)
        clock=benchmark['final_timesteps'];source=run/'final'
        assess(source,'rear_parking/runs/mixed_parking_rehearsal_20261113/ordinary_validation.json',run/'ordinary',8)
        assess(source,'rear_parking/runs/parallel_active_learning_20261113/project/validation_alignment.json',run/'alignment',2)
        (out/'progress.json').write_text(json.dumps(dict(round=number,bundle=str(source),timesteps=clock))+'\n')


if __name__=='__main__':main()
