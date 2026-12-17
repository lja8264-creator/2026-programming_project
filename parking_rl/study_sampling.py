"""Training-only start curriculum; fixed validation and held-out cases stay put."""
import copy
import json
from pathlib import Path
import numpy as np
from .generalization_env import GeneralizationParkingEnv
from .geometry import rotation,wrap
from .learning import write_json


def pose_key(row):
    return (row['bay_index'],)+tuple(round(float(row['state'][k]),8) for k in ('x','y','yaw','gear'))


def prepare_starts(config,output,reserved,per_target=12,seed=2026111601):
    """Retain every broad start, add close ordinary entries with physical checks.

    Geometry validity is not a promise that every state has a solvable path.
    Expert path feasibility is audited separately in the expert collection stage.
    """
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    original=copy.deepcopy(config['direct_ppo']['training_starts'])
    rng=np.random.default_rng(seed);seen={pose_key(r) for r in original}|set(reserved)
    env=GeneralizationParkingEnv(config);added=[];rejected=0;counts={}
    try:
        for index,bay in enumerate(config['layout']['bays']):
            if bay['id'] not in config['direct_ppo']['target_ids'] or bay.get('parking_style')=='parallel':continue
            turn=rotation(bay['yaw']);v=config['vehicle']
            goal=np.array([bay['x'],bay['y']])-turn@[(v['front']-v['rear'])/2,0.]
            local=[]
            for _ in range(per_target*500):
                xy=goal+turn@np.array([rng.uniform(.45,2.),rng.uniform(-.12,.12)])
                row=dict(stage=3,bay_index=index,start_kind='ordinary_near_entry_partial',
                    state=dict(x=float(xy[0]),y=float(xy[1]),yaw=wrap(bay['yaw']+rng.uniform(-.08,.08)),
                        speed=0.,steer=0.,gear=-1),training_scope='partial_entry_not_full_parking')
                if pose_key(row) in seen:continue
                try:env.reset(seed=seed+len(added)+len(local),options=row)
                except ValueError as error:
                    if 'Requested start is invalid/colliding/outside' not in str(error):raise
                    rejected+=1;continue
                if env.parking_geometry():continue
                seen.add(pose_key(row));local.append(row)
                if len(local)==per_target:break
            if not local:raise ValueError('No valid near-entry starts for '+bay['id'])
            counts[bay['id']]=len(local);added+=local
    finally:env.close()
    write_json(root/'starts.json',dict(starts=original+added))
    write_json(root/'sampling_audit.json',dict(original_starts=len(original),added_partial_starts=len(added),
        added_by_target=counts,rejected_physical_starts=rejected,all_original_starts_preserved=True,
        reserved_starts_excluded=True,geometry_validity_only=True,expert_feasibility_checked_separately=True))
    near=copy.deepcopy(config['generalization_training']);wide=copy.deepcopy(near)
    near.update(rehearsal_position_jitter_m=.08,rehearsal_yaw_jitter_deg=2.)
    near['by_start_kind']['parallel_full_outside'].update(position_jitter_m=.2,yaw_jitter_deg=5.)
    near['by_start_kind']['parallel_entry'].update(position_jitter_m=.1,yaw_jitter_deg=2.)
    base=copy.deepcopy(config['auto_training']['profiles'][0]);profiles=[]
    for name,rule in [('all_types_nearby',near),('all_types_original_variation',wide)]:
        profile=copy.deepcopy(base);profile.update(name=name,start_bank=str((root/'starts.json').resolve()),
            generalization_training=rule)
        profile.pop('demonstration_anchor',None);profiles.append(profile)
    return profiles
