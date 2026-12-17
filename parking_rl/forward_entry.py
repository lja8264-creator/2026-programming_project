"""Start at the saved map entrance in D; learn forward entry before rear parking.

No reference path, teacher actions, or MORAI commands. Old runs are preserved.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import numpy as np
import yaml
from .geometry import rotation,wrap


def validate_rule(rule):
    xy=np.asarray(rule['xy'],float)
    numbers=[rule[k] for k in ('yaw','inside_m','progress_reward','violation_penalty')]
    if xy.shape!=(2,) or not np.isfinite(xy).all() or not np.isfinite(numbers).all():
        raise ValueError('Invalid forward entry geometry/reward')
    if rule['inside_m']<=0 or rule['progress_reward']<=0 or rule['violation_penalty']>=0:
        raise ValueError('Invalid forward entry distance/reward signs')


def upgrade(source,config,output):
    """Append four observable entry features; preserve the 61-input actor exactly."""
    import torch
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    from .env import ParkingEnv,load_config
    from .providers import observation_contract
    from .learning import TimedPPO,load_policy,save_bundle,write_json
    source=Path(source);output=Path(output)
    if output.exists():raise ValueError('Warm start output must be new')
    previous=load_config(source/'config.yaml')
    old_names=observation_contract(previous)[1];names=observation_contract(config)[1]
    if len(old_names)!=61 or len(names)!=65 or names[:61]!=old_names:
        raise ValueError('Expected append-only 61-to-65 entry observation upgrade')
    if previous['vehicle']!=config['vehicle']:raise ValueError('Vehicle contract differs')
    old,old_norm=load_policy(source,previous);cfg=config['training']
    base=DummyVecEnv([lambda:ParkingEnv(config)])
    norm=VecNormalize(base,norm_obs=True,norm_reward=False,gamma=cfg['gamma'])
    try:
        if old_norm is None:raise ValueError('Expected normalized source policy')
        for name in ('mean','var'):getattr(norm.obs_rms,name)[:61]=getattr(old_norm.obs_rms,name)
        norm.obs_rms.count=old_norm.obs_rms.count;norm.ret_rms=copy.deepcopy(old_norm.ret_rms)
        norm.clip_obs=old_norm.clip_obs;norm.epsilon=old_norm.epsilon;norm.training=False
        model=TimedPPO('MlpPolicy',norm,device=cfg['device'],seed=cfg['seed'],
            **{k:cfg[k] for k in ('learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef')},
            policy_kwargs=dict(net_arch=cfg['net_arch'],activation_fn=old.policy.activation_fn),verbose=0)
        outgoing=model.policy.state_dict();expanded=[]
        for key,value in old.policy.state_dict().items():
            if outgoing[key].shape==value.shape:outgoing[key]=value.clone()
            elif key in ('mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight') and outgoing[key].shape==(value.shape[0],65):
                outgoing[key]=torch.zeros_like(outgoing[key]);outgoing[key][:,:61]=value;expanded.append(key)
            else:raise ValueError(f'Unsupported architecture change: {key}')
        if len(expanded)!=2:raise ValueError('Expected actor and critic input expansion')
        model.policy.load_state_dict(outgoing);model.num_timesteps=old.num_timesteps
        save_bundle(model,config,output,norm)
        write_json(output/'migration.json',dict(source=str(source.resolve()),old_inputs=61,new_inputs=65,
            old_weights_and_normalization='copied',new_weights='zero',new_stats='mean0 variance1',
            optimizer_reset=True,timesteps=model.num_timesteps))
    finally:
        if old_norm is not None:old_norm.close()
        norm.close()


def build(source,entrance_path,output,per_bay=16):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from .env import ParkingEnv,load_config
    from .model import State,footprint
    from .direct_ppo import latest_bundle
    from .learning import write_json
    root=Path(output)
    if root.exists():raise ValueError('Preserve existing experiments: use a new output')
    if per_bay<2:raise ValueError('Need at least two training starts per bay')
    source=latest_bundle(source);c=load_config(source/'config.yaml')
    entrance=json.loads(Path(entrance_path).expanduser().read_text())
    if entrance['frame_id']!=c['layout']['world_frame'] or entrance['map_id']!=1:
        raise ValueError('Entrance map/frame does not match the training map')
    yaw=wrap(entrance['yaw']-c['layout']['world_yaw'])
    xy=(np.asarray(entrance['xy'],float)-c['layout']['world_origin'])@rotation(c['layout']['world_yaw'])
    direction=np.array([math.cos(yaw),math.sin(yaw)])
    c['observation']['forward_entry']=True
    c['simulation']['forward_entry']=dict(xy=xy.tolist(),yaw=yaw,inside_m=8.,progress_reward=5.,violation_penalty=-30.)
    c['simulation']['horizon']=420.
    c['training'].update(learning_rate=1e-4,ent_coef=.005,eval_episodes=11,
        stop_file=str(root/'STOP'),freeze_obs_normalization=True)
    # The saved point is just outside the surveyed aisle. Find the earliest
    # whole-body-valid point along its inward heading; never enlarge the map.
    aisle=unary_union([Polygon(p) for p in c['layout']['aisle_polygons']])
    env=ParkingEnv(c);offset=None
    try:
        for distance in np.arange(0.,5.01,.05):
            state=State(*(xy+direction*distance),yaw,gear=1)
            if not aisle.covers(Polygon(footprint(state,c['vehicle'])).buffer(.12)):continue
            try:
                for index in range(len(c['layout']['bays'])):
                    env.reset(options=dict(stage=3,bay_index=index,state=state.to_dict()))
            except ValueError:continue
            offset=float(distance);break
        if offset is None:raise ValueError('Saved directed entrance has no full-body-valid inward start within 5m')
        anchor=xy+direction*(offset+.15)
        def sample(seed,count):
            rng=np.random.default_rng(seed);rows=[]
            for index in range(len(c['layout']['bays'])):
                accepted=0
                for _ in range(count*100):
                    position=anchor+rotation(yaw)@rng.uniform([0.,-.06],[.25,.06])
                    state=State(float(position[0]),float(position[1]),wrap(yaw+rng.uniform(-.015,.015)),gear=1)
                    if not aisle.covers(Polygon(footprint(state,c['vehicle'])).buffer(.12)):continue
                    options=dict(stage=3,bay_index=index,state=state.to_dict(),start_kind='map_entrance_forward')
                    try:env.reset(seed=seed+len(rows),options=options)
                    except ValueError:continue
                    rows.append(options);accepted+=1
                    if accepted==count:break
                if accepted!=count:raise ValueError('Insufficient valid entrance starts')
            return rows
        train=sample(91000000,per_bay);valid=sample(92000000,1);held=sample(93000000,2)
    finally:env.close()
    signatures=lambda rows:{json.dumps(r['state'],sort_keys=True) for r in rows}
    if signatures(train)&(signatures(valid)|signatures(held)) or signatures(valid)&signatures(held):
        raise ValueError('Train/evaluation start overlap')
    c['direct_ppo']=dict(training_starts=train,target_ids=[b['id'] for b in c['layout']['bays']],
        source_bundle=str(source.resolve()),required_observation_inputs=65,
        scope='Saved RViz map entrance, D-only inward entry to 8m gate, then rear parking; offline known map',
        action_controller='PPO at every decision; invalid early reverse terminates episode',live_deployment_accepted=False)
    root.mkdir(parents=True)
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    write_json(root/'entrance.json',entrance)
    for split,rows in [('validation',valid),('held_out',held)]:
        write_json(root/(split+'.json'),dict(split=split,cases=[dict(name=f'{split}_{i:03d}',stage=3,
            seed=94000000+i+(10000 if split=='held_out' else 0),options=row) for i,row in enumerate(rows)]))
    upgrade(source,c,root/'warm_start')
    report=dict(source=str(source.resolve()),entrance=entrance,entrance_local_xy=xy.tolist(),entrance_local_yaw=yaw,
        first_full_body_valid_offset_m=offset,start_anchor_inward_offset_m=offset+.15,entry_gate_inside_m=8.,
        start_gear=1,reverse_before_entry='failure before actuation',map_enlarged=False,
        training_starts=len(train),validation_starts=len(valid),held_out_starts=len(held),
        horizon_s=420.,command_speed_cap_mps=c['simulation']['command_speed_cap_mps'],
        previous_runs_preserved=True,commands_sent=False)
    write_json(root/'provenance.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='rear_parking/runs/parking_boundary_ppo_v2')
    p.add_argument('--entrance',default='~/.ros/morai_parking/entrance.json')
    p.add_argument('--output',default='rear_parking/configs/ppo_forward_entry_v3')
    p.add_argument('--per-bay',type=int,default=16)
    a=p.parse_args();print(json.dumps(build(a.source,a.entrance,a.output,a.per_bay),indent=2))


if __name__=='__main__':main()
