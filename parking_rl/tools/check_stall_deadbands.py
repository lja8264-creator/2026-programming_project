"""Offline diagnostic only: no live profile changes or invented PPO actions."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
from parking_rl.env import load_config
from parking_rl.learning import load_policy,evaluate,write_json
from parking_rl.stall_recovery import RecoveryEnv


def check(job):
    label,bundle,band=job
    config=load_config(Path(bundle)/'config.yaml')
    config['direct_ppo']['live_speed_deadband_mps']=band
    options=json.loads(Path('rear_parking/runs/morai_stall_history_20261110_01/recorded.json').read_text())['options']
    model,norm=load_policy(bundle,config)
    root=Path('rear_parking/reports/stall_deadband_diagnostic')/f'{label}_{band}'
    try:
        result=evaluate(model,config,[dict(name='recorded_training_stall',stage=3,seed=321,options=options)],
            norm,env_factory=RecoveryEnv,record=root)
        result.update(execution_deadband_mps=band,commands_sent=False,
            training_profile_changed=band!=.01,scope='Recorded TRAIN state; not held-out evidence')
        write_json(root/'result.json',result)
        return dict(label=label,deadband=band,result=result['aggregate'])
    finally:norm.close()


if __name__=='__main__':
    root=Path('rear_parking/reports/stall_deadband_diagnostic');root.mkdir(exist_ok=False)
    sources=[('history_ppo','rear_parking/runs/morai_stall_history_fit_20261110_01/ppo/final'),
             ('history_local_norm','rear_parking/runs/morai_stall_history_fit_20261110_02/model')]
    jobs=[(label,bundle,band) for label,bundle in sources for band in (.01,.025,.05)]
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
        rows=list(pool.map(check,jobs))
    write_json(root/'comparison.json',rows)
    for row in rows:print(row,flush=True)
