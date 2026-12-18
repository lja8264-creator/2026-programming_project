"""Offline real-stall checkpoint comparison; PPO actions only, no route follower."""
import copy,json
from pathlib import Path
import numpy as np
from parking_rl.direct_live import LiveParkingEnv
from parking_rl.env import load_config
from parking_rl.hierarchy import FrozenRear
from parking_rl.learning import write_json

root=Path('rear_parking/reports/stalled_model_comparison');root.mkdir(exist_ok=False)
trial=sorted(Path('rear_parking/reports/rviz_parking_0knlDP/selector').glob('click_*'),key=lambda p:p.stat().st_mtime)[-1]/'active'
events=[json.loads(x) for x in (trial/'live/events.jsonl').read_text().splitlines()]
last=next(x for x in reversed(events) if x['kind']=='tick');start=last['observed']['training_state']
sources={
 'near_v5':'rear_parking/runs/parking_near_bay_20261110_030231_9ugxvrhx/final',
 'curriculum_814k':'rear_parking/runs/parking_curriculum_20261110_042304_ge4kgzta/round_003/checkpoint_814002',
 'fit_continuous_1':'rear_parking/runs/parking_recovery_fit_20261110_01/model',
 'fit_continuous_2':'rear_parking/runs/parking_recovery_fit_20261110_02/model',
 'retained_68':'rear_parking/deployments/morai_ppo_v8_20261110/policies/retained_68/policy',
 'latest_68':'rear_parking/deployments/morai_ppo_v8_20261110/policies/latest_68/policy'}
results={}
for label,bundle in sources.items():
 if not Path(bundle).exists():continue
 c=load_config(Path(bundle)/'config.yaml')
 c['direct_ppo']['live_map_region_veto']=False;c['direct_ppo']['live_speed_deadband_mps']=.01
 index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']=='bay_17')
 options=dict(state=copy.deepcopy(start),stage=3,bay_index=index,start_kind='recorded_morai_stall')
 env=LiveParkingEnv(c);actor=FrozenRear(bundle,c);trace=[]
 try:
  obs,info=env.reset(seed=8,options=options)
  for _ in range(360):
   action=actor.predict(obs);obs,reward,term,trunc,info=env.step(action)
   trace.append(dict(state=info['state'],action=action.tolist(),reward=reward,reason=info['reason'],time=info['elapsed']))
   if term or trunc:break
  results[label]=dict(bundle=bundle,reason=info['reason'],elapsed=info['elapsed'],position_error=info['position_error'],angle_error=info['angle_error'],displacement_m=float(np.linalg.norm(env.state.pose()[:2]-[start['x'],start['y']])),inputs=actor.size)
  write_json(root/(label+'.json'),dict(config=c,options=options,trace=trace,result=results[label]))
 except Exception as error:results[label]=dict(bundle=bundle,error=str(error))
 finally:env.close();actor.close()
 write_json(root/'comparison.json',dict(source=str(trial),results=results,commands_sent=False,scope='Single recorded stall, not generalization evidence'))
 print(label,results[label],flush=True)
