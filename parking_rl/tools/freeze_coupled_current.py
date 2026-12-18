"""Freeze a neural current-pose candidate and test fresh start perturbations."""
import argparse,copy,json,hashlib,math,shutil
from pathlib import Path
import numpy as np
import yaml
from parking_rl.env import load_config
from parking_rl.execution_model import ExecutionParkingEnv
from parking_rl.learning import write_json
from parking_rl.parallel_evaluation import evaluate_bundle


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='rear_parking/runs/coupled_current_20261110_01/ppo/final')
    parser.add_argument('--output',default='rear_parking/deployments/morai_coupled_current_v2_20261110')
    args=parser.parse_args()
    experiment=Path('rear_parking/runs/coupled_current_20261110_01')
    root=Path(args.output);root.mkdir(exist_ok=False)
    source=Path(args.source)
    shutil.copytree(source,root/'policy')
    config=load_config(source/'config.yaml')
    options=json.loads((experiment/'recorded.json').read_text())['options']
    state=options['state'];center=[state[k] for k in ('x','y','yaw')]
    config['direct_ppo'].update(stopped_initialization=dict(wire_gear=2,front_steer_rad=0.),
        start_admission=dict(center=center,position_tolerance_m=.12,yaw_tolerance_rad=.02))
    (root/'runtime.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    rng=np.random.default_rng(711700);cases=[]
    for i in range(8):
        row=copy.deepcopy(options)
        row['state'].update(x=state['x']+float(rng.uniform(-.075,.075)),
            y=state['y']+float(rng.uniform(-.075,.075)),yaw=state['yaw']+float(rng.uniform(-.015,.015)))
        cases.append(dict(name=f'coupled_heldout_{i}',stage=3,seed=711800+i,options=row))
    write_json(root/'heldout_manifest.json',dict(split='held_out',cases=cases,
        scope='New positions within a 0.12m start neighbourhood; not global success evidence'))
    result=evaluate_bundle(root/'policy',config,cases,workers=2,env_factory=ExecutionParkingEnv,
        progress_file=root/'heldout.progress.json')
    write_json(root/'heldout.json',result)
    write_json(root/'manifest.json',dict(source=str(source),supervised_warm_start=True,
        additional_ppo_steps_in_this_bundle=8192 if source.parent.name=='ppo' else 0,
        policy_timesteps=json.loads((source/'metadata.json').read_text())['timesteps'],
        planner_at_inference=False,automatic_deployment=False,morai_success_verified=False,
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'policy').iterdir() if p.is_file()},
        runtime_sha256=hashlib.sha256((root/'runtime.yaml').read_bytes()).hexdigest()))
    print(result['aggregate'],flush=True)
