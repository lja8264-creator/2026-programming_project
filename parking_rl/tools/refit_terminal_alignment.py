"""Refit already audited terminal demonstrations with stable normalization transfer."""
from pathlib import Path
import json,yaml
from parking_rl.env import load_config
from parking_rl.execution_model import ExecutionParkingEnv
from parking_rl.learning import train,load_policy,evaluate,write_json
from parking_rl.stall_demonstrations import fit


if __name__=='__main__':
    experiment=Path('rear_parking/runs/terminal_alignment_20261110_02')
    root=Path('rear_parking/runs/terminal_alignment_stable_20261110_01')
    source=Path('rear_parking/deployments/morai_coupled_current_v2_20261110/policy')
    fit(experiment,experiment/'dataset',source,root,epochs=2500,recalibrate=True)
    config=load_config(experiment/'config.yaml')
    config['training']['stop_file']=str((root/'STOP').resolve())
    description=json.loads((experiment/'dataset/dataset.json').read_text())
    config['training']['demonstration_anchor']=dict(dataset=str((experiment/'dataset').resolve()),
        sha256=description['splits']['train']['sha256'],steps=8,batch_size=256,coefficient=.3,action_weights=[1.,4.])
    cases=json.loads((experiment/'validation.json').read_text())['cases']
    model,norm=load_policy(root/'model',config)
    try:
        result=evaluate(model,config,cases,norm,env_factory=ExecutionParkingEnv,record=root/'neural_execution_trace')
        write_json(root/'neural_execution_validation.json',result);print('Stable terminal neural',result['aggregate'],flush=True)
    finally:norm.close()
    report=train(config,root/'ppo',8192,experiment/'validation.json',root/'model',ExecutionParkingEnv)
    model,norm=load_policy(root/'ppo/final',config)
    try:
        result=evaluate(model,config,cases,norm,env_factory=ExecutionParkingEnv,record=root/'ppo_execution_trace')
        write_json(root/'ppo_execution_validation.json',result);print('Stable terminal PPO',result['aggregate'],flush=True)
    finally:norm.close()
    write_json(root/'result.json',dict(ppo_benchmark=report,validation=result['aggregate'],commands_sent=False))
