"""Small controlled throughput check, preserving the real training checkpoint."""
import argparse
import copy
import json
from pathlib import Path
import time
from parking_rl.env import load_config
from parking_rl.learning import train,write_json
from parking_rl.direct_ppo import DirectParkingEnv


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--steps',type=int,default=512)
    parser.add_argument('--env-counts',type=int,nargs='+',default=[1,2,4])
    parser.add_argument('--mixed',action='store_true')
    args=parser.parse_args();root=Path(args.output)
    if root.exists():raise ValueError('Benchmark output must be new')
    root.mkdir(parents=True)
    c=load_config('rear_parking/configs/ppo_parking_curriculum_v6/config.yaml')
    if args.mixed:
        from parking_rl.parking_curriculum import mixed_case_settings
        mixed_case_settings(c)
    validation=c['auto_training']['profiles'][0]['validation'];c.pop('auto_training')
    results=[]
    for count in args.env_counts:
        if count<1 or 512%count:raise ValueError('Environment count must divide 512')
        config=copy.deepcopy(c)
        config['training'].update(num_envs=count,n_steps=512//count,eval_every=1000000,
            checkpoint_every=1000000,stop_file=str(root/'STOP'))
        begin=time.perf_counter()
        report=train(config,root/f'envs_{count}',args.steps,
            validation,
            args.source,env_factory=DirectParkingEnv)
        item=dict(envs=count,fps=report['steps_per_second'],training_seconds=report['wall_seconds'],
            total_wall_seconds=time.perf_counter()-begin,total_rollout_steps=report['total_rollout_steps'])
        results.append(item);write_json(root/'summary.json',results);print(json.dumps(item),flush=True)


if __name__=='__main__':main()
