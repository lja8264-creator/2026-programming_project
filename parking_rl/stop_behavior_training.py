"""Prepare a checkpoint-preserving revision for unproductive parking stops."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import shutil
import numpy as np
import yaml
from .env import ParkingEnv,load_config
from .generalization_training import valid_reset,perturb
from .geometry import rotation,wrap
from .learning import fingerprint,write_json


def build(parent,source,output):
    parent=Path(parent).resolve();source=Path(source).resolve();root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve existing projects: choose a new output')
    shutil.copytree(parent,root,ignore=shutil.ignore_patterns('warm_start','before_activation','activation.json','first_round_verified.json'))
    # Rebase the copied project, without rewriting any old branch assets.
    for p in root.rglob('*'):
        if p.suffix in ('.json','.yaml'):
            p.write_text(p.read_text().replace(str(parent),str(root)))
    c=load_config(root/'config.yaml');original=load_config(source/'config.yaml')
    if fingerprint(c)!=fingerprint(original):raise ValueError('Resume input/action contract differs')
    meta=json.loads((source/'metadata.json').read_text())
    if hashlib.sha256((source/'model.zip').read_bytes()).hexdigest()!=meta['model_sha256']:
        raise ValueError('Saved source checkpoint changed')
    shutil.copytree(source,root/'warm_start')
    c['speed_profile_training']['warm_start']=str(root/'warm_start')
    c['training']['stop_file']=str(root/'STOP')
    c['unproductive_stop_training']=dict(schema='parking_stop_progress_v1',grace_s=1.5,
        progress_m=.1,progress_yaw_rad=math.radians(2.),rate=-.25,max_cost=6.)
    focus_path=root/'focus_starts.json';focus=json.loads(focus_path.read_text())['starts']
    index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']=='bay_15');bay=c['layout']['bays'][index]
    turn=rotation(bay['yaw']);v=c['vehicle'];goal=np.array([bay['x'],bay['y']])-turn@[(v['front']-v['rear'])/2,0.]
    rng=np.random.default_rng(202611152);env=ParkingEnv(c);fine=[];observed=[]
    try:
        for _ in range(4000):
            xy=goal+turn@np.array([rng.uniform(.28,1.2),rng.uniform(-.15,.15)])
            row=dict(stage=3,bay_index=index,start_kind='finish_alignment',state=dict(x=float(xy[0]),y=float(xy[1]),
                yaw=wrap(bay['yaw']+rng.uniform(-math.radians(4),math.radians(4))),speed=0.,steer=0.,gear=-1))
            if valid_reset(env,row):fine.append(row)
            if len(fine)==48:break
        if len(fine)!=48:raise ValueError('Could not generate physically valid finish-alignment starts')
        import csv
        previous=source.parent.parent
        for directory in [source.parent,*(source.parent/'workers').glob('env_*')]:
            path=directory/'reward_terms.csv'
            if not path.exists():continue
            for t in csv.DictReader(path.open()):
                if t['target_id']!='bay_15' or t['reason']!='running' or abs(float(t['command_speed']))>.001:continue
                if abs(float(t['actual_speed']))>.025:continue
                state={k:float(t['actual_'+k]) for k in ('x','y','yaw','speed','steer')};state['gear']=int(float(t['actual_gear']))
                if state['gear'] not in (-1,1) or not .25<np.linalg.norm(np.array([state['x'],state['y']])-goal)<2.:continue
                row=dict(stage=3,bay_index=index,state=state,start_kind='observed_finish_stall')
                row['state'].update(speed=0.,steer=0.)
                if valid_reset(env,row) and all(np.linalg.norm(np.array([state['x'],state['y']])-
                    np.array([r['state']['x'],r['state']['y']]))>.1 for r in observed):observed.append(row)
                if len(observed)>=16:break
        focus+=fine+observed;write_json(focus_path,dict(starts=focus))
        def finish_cases(seed):
            rr=np.random.default_rng(seed);cases=[]
            for _ in range(4000):
                row=perturb(fine[len(cases)%len(fine)],rr,.12,2.)
                if not valid_reset(env,row):continue
                row['randomize_guard']=True
                cases.append(dict(name=f'finish_{seed}_{len(cases):03d}',seed=seed+len(cases),stage=3,options=row))
                if len(cases)==24:return cases
            raise ValueError('Cannot generate separate finish evaluation cases')
        write_json(root/'finish_validation.json',dict(split='validation',cases=finish_cases(191000000)))
        write_json(root/'finish_held_out.json',dict(split='held_out',cases=finish_cases(192000000)))
        c['auto_training']['comparison_manifests']=[str(root/'finish_validation.json')]
        # Reapply the focus bank; other bays remain in their original worker pool.
        from .auto_train import apply_profile
        apply_profile(c,c['auto_training']['profiles'][0])
        (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
        write_json(root/'stop_revision.json',dict(parent=str(parent),source=str(source),source_timesteps=meta['timesteps'],
            source_sha256=meta['model_sha256'],fine_alignment_starts=len(fine),observed_training_stalls=len(observed),
            rule=c['unproductive_stop_training'],normalization_and_weights_copied=True,
            old_idle_rule_preserved=True,actions_never_overridden=True,live_deployment_changed=False,
            vehicle_commands_sent=False,source_controller=str(previous)))
        parent_provenance=json.loads((root/'provenance.json').read_text())
        write_json(root/'parent_provenance.json',parent_provenance)
        parent_provenance.update(source=str(source),source_timesteps=meta['timesteps'],
            source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},
            focus_anchors=len(focus),fine_alignment_starts=len(fine),observed_training_stalls=len(observed),
            reward_unchanged=False,original_reward_coefficients_preserved=True,
            additional_training_reward=c['unproductive_stop_training'])
        write_json(root/'provenance.json',parent_provenance)
        return root/'config.yaml'
    finally:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',required=True)
    p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    print(build(a.parent,a.source,a.output),flush=True)


if __name__=='__main__':main()
