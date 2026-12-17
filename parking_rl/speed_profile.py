"""Explicit offline adaptation to a faster cruise and slower parking command cap."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import yaml
from .direct_ppo import latest_bundle
from .env import ParkingEnv,load_config
from .learning import fingerprint,load_policy,save_bundle,write_json


SPEED_KEYS=('command_speed_cap_mps','parking_speed_cap_mps',
            'parking_slowdown_distance_m','parking_speed_transition_m','maneuver_speed_profile')


def adapt(source,config,output):
    """Preserve policy/statistics, explicitly version the changed action envelope."""
    source=Path(source);output=Path(output)
    if output.exists():raise ValueError('Adaptation output must be new')
    old=load_config(source/'config.yaml')
    before=copy.deepcopy(old);after=copy.deepcopy(config)
    for item in (before,after):
        item.pop('training',None)
        for key in SPEED_KEYS:item['simulation'].pop(key,None)
    if before!=after:raise ValueError('Speed adaptation may only change speed profile and training settings')
    probe=ParkingEnv(config);probe.close()
    model,norm=load_policy(source,old)
    try:
        save_bundle(model,config,output,norm)
        report=dict(source=str(source.resolve()),source_timesteps=model.num_timesteps,
            old_speed_profile={key:old['simulation'].get(key) for key in SPEED_KEYS},
            new_speed_profile={key:config['simulation'].get(key) for key in SPEED_KEYS},
            actor_critic_weights='unchanged',normalization='unchanged and frozen',
            action_normalization_max_speed_mps=config['vehicle']['max_speed'],
            training_dynamics_changed=True,old_preprocessing=fingerprint(old),
            new_preprocessing=fingerprint(config),commands_sent=False)
        write_json(output/'adaptation.json',report)
        return report
    finally:
        if norm is not None:norm.close()


def build(source,output,cruise=.5,parking=.35):
    source=latest_bundle(source);root=Path(output)
    if root.exists():raise ValueError('Preserve previous experiments: output must be new')
    c=load_config(source/'config.yaml')
    c['simulation'].update(command_speed_cap_mps=cruise,parking_speed_cap_mps=parking,
                           parking_slowdown_distance_m=6.,parking_speed_transition_m=2.)
    c['training'].update(stop_file=str(root/'STOP'),freeze_obs_normalization=True,
        resume_timestep_floor=json.loads((source/'metadata.json').read_text())['timesteps'])
    probe=ParkingEnv(c);probe.close()
    root.mkdir(parents=True)
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    previous=source.parent
    # Fixed starts make before/after speed validation comparable.
    job_path=previous/'learner_job.json'
    if not job_path.exists():raise ValueError('Source run has no recorded launch configuration')
    command=json.loads(job_path.read_text())['command']
    previous_config=Path(command[command.index('--config')+1]).parent
    for name in ('validation.json','held_out.json','entrance.json'):
        shutil.copy2(previous_config/name,root/name)
    report=adapt(source,c,root/'warm_start')
    report.update(source_run=str(previous.resolve()),train_validation_starts='preserved',
        entry_rule='unchanged: D at entrance, forward to 8m gate',parking_slowdown='0.35m/s within 6m; ramp to 0.5m/s by 8m',
        previous_runs_preserved=True,live_deployment_changed=False)
    write_json(root/'provenance.json',report)
    return report


def build_maneuver(source,template,output):
    """Prepare an isolated 3km/h training project; do not replace a live job."""
    from .maneuver_speed import with_three_kph
    source=Path(source).resolve();root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve previous experiments: output must be new')
    old=load_config(source/'config.yaml');base=load_config(template)
    for key in ('vehicle','layout','observation','reward'):
        if old.get(key)!=base.get(key):raise ValueError('Speed project must preserve '+key)
    speed=with_three_kph(old)
    previous_anchor=copy.deepcopy(base['training'].get('demonstration_anchor'))
    # Existing demonstrations use another action envelope. Never relabel them
    # as 3km/h successes; retain the files and inherited neural weights.
    speed['training'].pop('demonstration_anchor',None)
    root.mkdir(parents=True)
    report=adapt(source,speed,root/'warm_start')
    c=with_three_kph(base);c['training'].pop('demonstration_anchor',None)
    c['training'].update(freeze_obs_normalization=True,stop_file=str(root/'STOP'))
    auto=c['auto_training'];auto.update(resume_best={},resume_stale_rounds=0,
        resume_promotion_streak=0,resume_zero_success_rounds=0,resume_steering_limit_rounds=0,
        protect_validated_policy=True,validate_baseline=True,case_mode='mixed',resume_strategy='best')
    c['speed_profile_training']=dict(source=str(source),warm_start=str(root/'warm_start'),
        previous_demonstration_anchor=previous_anchor,
        demonstration_status='Previous data preserved; new-speed demonstrations require physical replay before use',
        old_validation_scores_not_reused=True,morai_commands_sent=False)
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    report.update(template=str(Path(template).resolve()),config=str(root/'config.yaml'),
        active_training_changed=False,prior_demonstration_data_preserved=True,
        prior_demonstration_actions_reused=False,validation_required=True,
        speed_kph=dict(cruise=3.,large_steering=1.5,final_alignment=.9))
    write_json(root/'provenance.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default='rear_parking/runs/parking_forward_entry_v3')
    p.add_argument('--output',default='rear_parking/configs/ppo_forward_entry_v4_speed')
    p.add_argument('--cruise-mps',type=float,default=.5)
    p.add_argument('--parking-mps',type=float,default=.35)
    p.add_argument('--maneuver',action='store_true')
    p.add_argument('--template',help='Existing protected mixed-training configuration for --maneuver')
    a=p.parse_args()
    if a.maneuver and not a.template:p.error('--maneuver requires --template')
    report=build_maneuver(a.source,a.template,a.output)if a.maneuver else build(a.source,a.output,a.cruise_mps,a.parking_mps)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
