"""Freeze and evaluate a single-bay PPO recovery candidate; no vehicle control."""
import copy
import json
from pathlib import Path
import shutil
import yaml
from parking_rl.env import load_config
from parking_rl.learning import write_json
from parking_rl.morai_current_start import snapshot_start
from parking_rl.parallel_evaluation import evaluate_bundle
from parking_rl.stall_recovery import RecoveryEnv


if __name__=='__main__':
    root=Path('rear_parking/deployments/morai_stall_candidate_20261110_01');root.mkdir(exist_ok=False)
    source=Path('rear_parking/runs/morai_stall_history_fit_20261110_01/ppo/final')
    shutil.copytree(source,root/'policy')
    config=load_config(source/'config.yaml')
    config['direct_ppo'].update(live_speed_deadband_mps=.05,target_ids=['bay_17'],
        runtime_policy_label='bay17_stall_recovery_68_candidate')
    (root/'runtime.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    cases=json.loads(Path('rear_parking/runs/morai_stall_history_20261110_01/validation.json').read_text())['cases']
    result=evaluate_bundle(root/'policy',config,cases,workers=4,env_factory=RecoveryEnv,
        progress_file=root/'validation.progress.json')
    write_json(root/'validation.json',result)
    snapshot=json.loads(Path('rear_parking/reports/stall_recovery_current_snapshot.json').read_text())
    state,notes=snapshot_start(snapshot,config)
    row=json.loads(Path('rear_parking/runs/morai_stall_history_20261110_01/recorded.json').read_text())['options']
    cases=[]
    for gear in (-1,1):
        options=copy.deepcopy(row);options['state']=dict(state,gear=gear)
        cases.append(dict(name=f'fresh_current_gear_{gear}',stage=3,seed=4911,options=options))
    result=evaluate_bundle(root/'policy',config,cases,workers=2,env_factory=RecoveryEnv,
        progress_file=root/'fresh_current.progress.json',record=root/'fresh_current_trace')
    write_json(root/'fresh_current.json',result)
    write_json(root/'candidate.json',dict(source=str(source),target='bay_17',automatic_deployment=False,
        new_ppo_environment_steps=8192,training_deadband_mps=.01,execution_deadband_mps=.05,
        scope='Experimental single-bay candidate; changed execution profile; broad retention unverified',
        commands_sent=False,morai_parking_success=False))
