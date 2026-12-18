"""Replay the recorded stalled state with two explicit actuator deadbands."""
import copy,json
from pathlib import Path
import numpy as np
from parking_rl.direct_live import LiveParkingEnv
from parking_rl.hierarchy import FrozenRear
from parking_rl.env import load_config
from parking_rl.learning import write_json

root=Path('rear_parking/reports/creep_stall_replay_v2');root.mkdir(exist_ok=False)
trial=Path('rear_parking/reports/rviz_parking_LOnz8r/selector/click_43754171215642/active')
record=json.loads((trial/'prepared/trajectory.json').read_text());config=record['config']
events=[json.loads(x) for x in (trial/'live/events.jsonl').read_text().splitlines()]
last=next(x for x in reversed(events) if x['kind']=='tick')
options=copy.deepcopy(record['options']);options['state']=last['observed']['training_state']
actor=FrozenRear(trial/'prepared/deployment/policy',config);results={}
try:
    for band in [.05,.01]:
        c=copy.deepcopy(config);c['direct_ppo']['live_speed_deadband_mps']=band
        env=LiveParkingEnv(c);obs,info=env.reset(seed=1,options=options);initial=env.state.pose().copy();trace=[]
        try:
            for _ in range(40):
                action=actor.predict(obs);obs,reward,ended,truncated,info=env.step(action)
                trace.append(dict(time=info['elapsed'],state=info['state'],action=action.tolist(),reward=reward,reason=info['reason']))
                if ended or truncated:break
            results[str(band)]=dict(displacement_m=float(np.linalg.norm(env.state.pose()[:2]-initial[:2])),reason=info['reason'],elapsed_s=info['elapsed'],final_speed_mps=env.state.speed,trace=trace)
        finally:env.close()
finally:actor.close()
write_json(root/'comparison.json',dict(source=str(trial),scope='2D prediction with original frozen PPO and explicit execution profile; no MORAI commands',results=results))
print({key:{k:v for k,v in value.items() if k!='trace'} for key,value in results.items()})
