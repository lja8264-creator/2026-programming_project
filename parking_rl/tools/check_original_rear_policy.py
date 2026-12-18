"""Evaluate the original learned 45-input rear PPO with its exact preprocessing."""
from concurrent.futures import ProcessPoolExecutor
import copy,json
import multiprocessing as mp
from pathlib import Path
import yaml
from parking_rl.direct_live import direct_snapshot_start
from parking_rl.env import load_config
from parking_rl.execution_model import ExecutionParkingEnv
from parking_rl.hierarchy import FrozenRear
from parking_rl.learning import fingerprint,write_json

ROOT=Path('rear_parking/reports/original_rear_current')
BUNDLE=Path('rear_parking/deployments/morai_rear_candidate_v1/policy')


def run(job):
    steer,mode=job;original=load_config(BUNDLE/'config.yaml');c=copy.deepcopy(original)
    mapped=load_config('rear_parking/configs/ppo_map_catalog_v4/config.yaml')
    c['layout']=mapped['layout'];c['simulation'].update(bounds=mapped['simulation']['bounds'],horizon=180.,stage=3,
        maneuver_drivable=True,exclude_other_bays=True,drivable_margin_m=.12)
    c['direct_ppo']=dict(required_observation_inputs=45,target_ids=['bay_17'],live_map_region_veto=False,
        live_speed_deadband_mps=.05,launch_steering_mode=mode,runtime_policy_label='original_rear45_current')
    c['execution_model']=dict(gear_ack_delay_s=.08842676499989466,control_period_s=.04,
        steering_mode=mode,speed_cap_mps=.25)
    assert fingerprint(c)==fingerprint(original)
    snapshot=json.loads(Path('rear_parking/reports/coupled_control_current_snapshot.json').read_text())
    state,notes=direct_snapshot_start(snapshot,c);state['gear']=-1
    if steer=='centered':state['steer']=0.
    options=dict(state=state,stage=3,bay_index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']=='bay_17'))
    env=ExecutionParkingEnv(c);actor=FrozenRear(BUNDLE,c);trace=[]
    try:
        obs,info=env.reset(seed=611122,options=options)
        for _ in range(360):
            action=actor.predict(obs);obs,reward,term,trunc,info=env.step(action)
            trace.append(dict(action=action.tolist(),state=info['state'],reward=reward,time=info['elapsed']))
            if term or trunc:break
        result={k:info[k] for k in ('reason','position_error','angle_error','elapsed','gear_switches','line_crossings')}
    except (ValueError,RuntimeError) as exc:result=dict(reason='error',error=str(exc))
    finally:actor.close();env.close()
    result.update(steering=steer,mode=mode)
    name=f'{steer}_{mode}';write_json(ROOT/(name+'.json'),dict(config=c,options=options,trace=trace,result=result,
        actor_inputs=45,preprocessing_unchanged=True,physical_speed_cap=.25,commands_sent=False))
    (ROOT/(name+'.yaml')).write_text(yaml.safe_dump(c,sort_keys=False))
    return result


if __name__=='__main__':
    ROOT.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        rows=list(pool.map(run,[(steer,mode) for steer in ('centered','measured')
            for mode in ('settle_before_motion','continuous_low_speed')]))
    write_json(ROOT/'comparison.json',rows)
    for row in rows:print(row,flush=True)
