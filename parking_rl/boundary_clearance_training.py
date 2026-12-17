"""Prepare a separate soft-clearance branch from a saved eight-worker PPO."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import yaml
from .env import load_config
from .learning import fingerprint,write_json
from .boundary_clearance import validate


def build(parent,source,output):
    parent=Path(parent).resolve();source=Path(source).resolve();root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve previous projects: choose a new output')
    c=load_config(parent/'config.yaml');old=load_config(source/'config.yaml')
    meta=json.loads((source/'metadata.json').read_text())
    if fingerprint(c)!=fingerprint(old):raise ValueError('Resume policy contract differs')
    if hashlib.sha256((source/'model.zip').read_bytes()).hexdigest()!=meta['model_sha256']:
        raise ValueError('Saved source checkpoint changed')
    root.mkdir(parents=True)
    excluded={'config.yaml','provenance.json','activation.json','first_round_verified.json'}
    for path in parent.iterdir():
        if path.is_file() and path.suffix in ('.json','.yaml') and path.name not in excluded:
            shutil.copy2(path,root/path.name)
    # Only project-local paths move; recorded physical states are copied exactly.
    c=yaml.safe_load(yaml.safe_dump(c,sort_keys=False).replace(str(parent),str(root)))
    targets=[b['id'] for b in c['layout']['bays'] if b['id'].startswith('angled_')]
    c['boundary_clearance_training']=dict(schema='parking_boundary_clearance_v1',target_ids=targets,
        soft_margin_m=.12,penalty_rate=-.25)
    validate(c)
    c['training']['stop_file']=str(root/'STOP')
    c['speed_profile_training']['warm_start']=str(root/'warm_start')
    c['auto_training'].update(start_profile=0,resume_best={},resume_promotion_streak=0,
        resume_stale_rounds=0,resume_zero_success_rounds=0,resume_steering_limit_rounds=0,
        validate_baseline=True)
    if c['training']['num_envs']!=8 or sum(b['workers'] for b in c['direct_ppo']['scenario_worker_buckets'])!=8:
        raise ValueError('Preserve the eight-worker scenario allocation')
    if fingerprint(c)!=fingerprint(old):raise ValueError('Observation/action contract changed')
    shutil.copytree(source,root/'warm_start')
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    shutil.copy2(parent/'provenance.json',root/'parent_provenance.json')
    write_json(root/'provenance.json',dict(parent=str(parent),source=str(source),source_timesteps=meta['timesteps'],
        source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},
        rule=c['boundary_clearance_training'],worker_buckets=c['direct_ppo']['scenario_worker_buckets'],
        source_weights_normalization_preserved=True,training_cases_unchanged=True,
        geometry_success_and_original_reward_unchanged=True,
        physical_body_and_swept_boundary_checks_preserved=True,
        penalty='-0.25 * simulated_seconds * max(0, 1 - clearance / 0.12)^2',
        live_deployment_changed=False,vehicle_commands_sent=False))
    return root/'config.yaml'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('parent','source','output'):parser.add_argument('--'+key,required=True)
    args=parser.parse_args();print(build(args.parent,args.source,args.output),flush=True)


if __name__=='__main__':main()
