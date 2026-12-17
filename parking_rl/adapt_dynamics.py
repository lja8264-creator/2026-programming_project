"""Build an isolated PPO adaptation experiment for measured response candidates.

No simulator commands or changes to existing models/runs. Observation/action
scales, geometry and reward remain the source policy's original contract.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import yaml
from .env import load_config
from .far_scenarios import generate
from .learning import fingerprint,write_json


def build(source,candidate,output):
    source=Path(source).resolve();candidate=Path(candidate).resolve();root=Path(output).resolve()
    if root.exists():raise ValueError('Use a new adaptation config directory')
    c=load_config(source/'config.yaml');old=copy.deepcopy(c)
    if len(fingerprint(c)['names'])!=45:raise ValueError('This adaptation experiment expects the original 45-input rear policy')
    report=json.loads(candidate.read_text());vehicle=report['candidate_vehicle']
    if vehicle.get('longitudinal_model')!='second_order_v1':raise ValueError('Expected second-order candidate')
    fixed=['wheelbase','front','rear','width','max_speed','max_steer','speed_deadband_mps']
    if any(vehicle.get(k)!=c['vehicle'].get(k) for k in fixed):raise ValueError('Geometry or observation/action scales changed')
    c['vehicle']=copy.deepcopy(vehicle)
    if fingerprint(c)!=fingerprint(old):raise ValueError('Observation preprocessing changed')
    c['training'].update(freeze_obs_normalization=True,curriculum=False,eval_deterministic=True)
    c['training'].pop('stop_file',None);c['training'].pop('resume_timestep_floor',None)
    c['simulation'].update(stage=3,start_mode='aisle',aisle_probability=1.)
    rules=c['simulation']['aisle_start'];rules.update(heading_mode='legacy',heading_blend=0.,heading_jitter_rad=math.radians(5),
        stand_off_m=[5.5,7.6],lateral_offset_m=[-1.,1.],goal_distance_m=[9.5,11.5],random_gear=True,both_directions=False,
        target_ids=[f'angled_{i:02d}' for i in range(6,12)])
    rules.pop('approach_choices',None)
    root.mkdir(parents=True)
    profile=dict(name='second_order_rear_adaptation',aisle_start=copy.deepcopy(rules),validation=str(root/'validation.json'))
    c['auto_training']=dict(steps_per_round=4096,max_rounds=None,profiles=[profile],
        promotion_success=1.,max_line_violation_rate=0.,promotion_checks=3,retention_success=.75,
        plateau_rounds=3,plateau_action='report',resume_strategy='best',selection_metric='clean_success_rate',
        selection_retention_guard=True,selection_retention_drop=.125,rollback_after_bad_rounds=3,
        rollback_success_drop=.2,rollback_retention_drop=.25,stop_on_target=False,recover_previous_profile=False,
        retention_manifests=[str(Path('rear_parking/configs/validation_far_near_retention.json').resolve())],
        comparison_manifests=[str(Path('rear_parking/configs/validation_longer_distance_95.json').resolve())],
        validation_seed_base=81000000,validation_repeats_by_style=dict(rviz_rear=2),validation_gears=[-1,1],held_out=None)
    summary=generate(c)
    # Independent full-episode starts and wider headings, never used for selection.
    held=copy.deepcopy(c);held['auto_training']['profiles'][0]['validation']=str(root/'held_out.json')
    held['auto_training']['profiles'][0]['aisle_start'].update(heading_jitter_rad=math.radians(7.5),lateral_offset_m=[-1.2,1.2])
    held['auto_training']['validation_seed_base']=91000000
    generate(held);p=root/'held_out.json';data=json.loads(p.read_text());data['split']='held_out'
    data['scope']='Independent episode starts and wider headings at the same six bays; not unseen-bay/map or MORAI evaluation. Never used for checkpoint selection.'
    write_json(p,data)
    c['dynamics_adaptation']=dict(candidate_only=True,morai_adopted=False,source_bundle=str(source),candidate_report=str(candidate),
        source_model_sha256=hashlib.sha256((source/'model.zip').read_bytes()).hexdigest(),
        candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
        held_out_manifest=str(p),stage='Rear parking only; does not train the front-approach policy or certify a hierarchy handoff',
        normalization='Frozen source statistics; same 45-input semantics',
        latent_state_note='Second-order response adds hidden acceleration/delay; observation/history expansion may be needed if adaptation stalls')
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    write_json(root/'provenance.json',dict(source=str(source),candidate=str(candidate),validation_summary=summary,
        validation_cases=len(json.loads((root/'validation.json').read_text())['cases']),held_out_cases=len(data['cases']),
        source_reward_unchanged=c['reward']==old['reward'],preprocessing_unchanged=fingerprint(c)==fingerprint(old),
        original_algorithm_settings_unchanged=all(c['training'][k]==old['training'][k] for k in ['learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef'])))
    return c


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['source','candidate','output']:p.add_argument('--'+name,required=True)
    a=p.parse_args();build(a.source,a.candidate,a.output);print('Created isolated rear-policy dynamics adaptation')


if __name__=='__main__':main()
