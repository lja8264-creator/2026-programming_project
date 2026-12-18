"""Same current pose, frozen PPO models, explicit live command-gating model."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy
import json
import multiprocessing as mp
from pathlib import Path
from parking_rl.direct_live import direct_snapshot_start
from parking_rl.env import load_config
from parking_rl.execution_model import ExecutionParkingEnv
from parking_rl.hierarchy import FrozenRear
from parking_rl.learning import write_json

ROOT=Path('rear_parking/reports/coupled_launch_comparison')
SOURCES={
 'previous61':'rear_parking/deployments/morai_ppo_v9_creep_20261110/policies/previous_61/policy',
 'near_v5':'rear_parking/runs/parking_near_bay_20261110_030231_9ugxvrhx/final',
 'curriculum814k':'rear_parking/runs/parking_curriculum_20261110_042304_ge4kgzta/round_003/checkpoint_814002',
 'retained68':'rear_parking/deployments/morai_ppo_v8_20261110/policies/retained_68/policy',
 'latest68':'rear_parking/deployments/morai_ppo_v8_20261110/policies/latest_68/policy',
 'history_ppo':'rear_parking/runs/morai_stall_history_fit_20261110_01/ppo/final',
 'local_norm_ppo':'rear_parking/runs/morai_stall_history_fit_20261110_02/ppo/final'}


def run(job):
    label,steering,mode=job;bundle=SOURCES[label]
    config=load_config(Path(bundle)/'config.yaml')
    config['direct_ppo'].update(live_map_region_veto=False,live_speed_deadband_mps=.05,
                                launch_steering_mode=mode)
    config['execution_model']=dict(gear_ack_delay_s=.08842676499989466,control_period_s=.04,steering_mode=mode)
    snapshot=json.loads(Path('rear_parking/reports/coupled_control_current_snapshot.json').read_text())
    state,notes=direct_snapshot_start(snapshot,config);state['gear']=-1
    if steering=='centered':state['steer']=0.
    index=next(i for i,b in enumerate(config['layout']['bays']) if b['id']=='bay_17')
    options=dict(state=state,bay_index=index,stage=3,start_kind='measured_current_launch_comparison')
    name=f'{label}_{steering}_{mode}';env=ExecutionParkingEnv(config);actor=FrozenRear(bundle,config);trace=[]
    result=dict(label=label,bundle=bundle,steering=steering,mode=mode)
    try:
        obs,info=env.reset(seed=611120,options=options)
        for _ in range(360):
            action=actor.predict(obs);obs,reward,term,trunc,info=env.step(action)
            trace.append(dict(action=action.tolist(),state=info['state'],reward=reward,time=info['elapsed']))
            if term or trunc:break
        result.update(reason=info['reason'],position_error=info['position_error'],angle_error=info['angle_error'],
                      elapsed=info['elapsed'],gear_switches=info['gear_switches'],line_crossings=info['line_crossings'])
    except (ValueError,RuntimeError) as error:result.update(reason='error',error=str(error))
    finally:actor.close();env.close()
    write_json(ROOT/(name+'.json'),dict(config=config,options=options,result=result,trace=trace,
        commands_sent=False,scope='Plant plus measured ACK/25Hz gear-launch gating; sensor outages not modeled'))
    return result


if __name__=='__main__':
    ROOT.mkdir(exist_ok=False);results=[]
    jobs=[(label,steering,mode) for label in SOURCES for steering in ('centered','measured')
          for mode in ('settle_before_motion','continuous_low_speed')]
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(run,j) for j in jobs]
        for future in as_completed(futures):
            result=future.result();results.append(result)
            write_json(ROOT/'comparison.json',results);print(result,flush=True)
