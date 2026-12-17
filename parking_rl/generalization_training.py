"""Build a separate continuous-start PPO project; never deploy or drive MORAI."""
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
from .geometry import rotation,wrap
from .learning import fingerprint,write_json
from .auto_train import apply_profile

ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'rear_parking/runs/parking_curriculum_20261115_012417_shdpdro_/round_671/final'


def valid_reset(env,row):
    try:env.reset(options=row);return True
    except ValueError as exc:
        if 'Requested start is invalid/colliding/outside' not in str(exc):raise
        return False


def perturb(row,rng,distance,degrees):
    result=copy.deepcopy(row);s=result['state']
    s['x']+=float(rng.uniform(-distance,distance));s['y']+=float(rng.uniform(-distance,distance))
    s['yaw']=wrap(s['yaw']+float(rng.uniform(-math.radians(degrees),math.radians(degrees))))
    return result


def build(output,source=SOURCE):
    root=Path(output).resolve();source=Path(source).resolve()
    if root.exists():raise ValueError('Preserve previous projects: use a new directory')
    c=load_config(source/'config.yaml');meta=json.loads((source/'metadata.json').read_text())
    if fingerprint(c)!=meta['preprocessing']:raise ValueError('Source observation contract changed')
    if hashlib.sha256((source/'model.zip').read_bytes()).hexdigest()!=meta['model_sha256']:
        raise ValueError('Source checkpoint hash changed')
    original=copy.deepcopy(c);c.pop('auto_training',None)
    c['training'].pop('stop_file',None);c['training'].pop('resume_timestep_floor',None)
    # Keep the existing physical map and reward; only replace reset/response training.
    c['training'].update(seed=202611151,learning_rate=1e-5,freeze_obs_normalization=True,
        num_envs=4,evaluation_workers=2,total_rollout_steps=2048,n_steps=512,
        checkpoint_every=2048,eval_deterministic=True)
    if c['training'].get('demonstration_anchor'):
        c['training']['demonstration_anchor']['coefficient']=.1
    focus='bay_15';index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==focus)
    root.mkdir(parents=True);env=ParkingEnv(c);rng=np.random.default_rng(202611151)
    focus_rows=[];rehearsal=[];rejected=[]
    try:
        for row in original['direct_ppo']['training_starts']:
            if not valid_reset(env,row):continue
            (focus_rows if row['bay_index']==index else rehearsal).append(copy.deepcopy(row))
        old_controller=source.parent.parent/'controller_config.yaml'
        if old_controller.exists():
            profiles=load_config(old_controller)['auto_training']['profiles']
            bank=json.loads(Path(profiles[-1]['start_bank']).read_text())['starts']
            for row in bank:
                bay=c['layout']['bays'][row['bay_index']]
                if bay.get('parking_style')=='parallel' and valid_reset(env,row):rehearsal.append(copy.deepcopy(row))
        for name in ('FO8BlP','q95VOl','LF6DLS'):
            path=ROOT/f'rear_parking/reports/ppo_morai_{name}/active/prepared/trajectory.json'
            if not path.exists():continue
            row=copy.deepcopy(json.loads(path.read_text())['options']);row['start_kind']='recorded_morai_start'
            if valid_reset(env,row):focus_rows.append(row)
            else:rejected.append(dict(source=str(path),reason='Physical map/collision reset rejected'))
        bay=c['layout']['bays'][index];vehicle=c['vehicle'];turn=rotation(bay['yaw'])
        goal=np.array([bay['x'],bay['y']])-turn@[(vehicle['front']-vehicle['rear'])/2,0.]
        recovery=[]
        for _ in range(3000):
            xy=goal+turn@np.array([rng.uniform(.4,3.5),rng.uniform(-.5,.5)])
            row=dict(stage=3,bay_index=index,start_kind='alignment_recovery',state=dict(
                x=float(xy[0]),y=float(xy[1]),yaw=wrap(bay['yaw']+rng.uniform(-.18,.18)),
                speed=0.,steer=0.,gear=int(rng.choice([-1,1]))))
            if valid_reset(env,row):recovery.append(row)
            if len(recovery)==48:break
        if len(recovery)!=48 or not focus_rows or not rehearsal:raise ValueError('Insufficient valid resets')
        focus_rows+=recovery
        # The failed final state may already cross a line/other bay. Preserve it
        # as a diagnostic instead of silently teaching from an invalid reset.
        failed=ROOT/'rear_parking/reports/parking_failure_audit_20261115/failure_cases_not_trained.json'
        if failed.exists():
            for case in json.loads(failed.read_text())['cases']:
                row=case['options']
                if not valid_reset(env,row):rejected.append(dict(source=case['id'],reason='Physical map/collision reset rejected'))
        write_json(root/'focus_starts.json',dict(starts=focus_rows))
        write_json(root/'rehearsal_starts.json',dict(starts=rehearsal))
        ids=sorted({c['layout']['bays'][r['bay_index']]['id'] for r in rehearsal})
        c['training_rehearsal']=dict(start_bank=str(root/'rehearsal_starts.json'),target_ids=ids,
            allocation='Half the workers retain ordinary and parallel parking; other half focuses bay_15')
        c['direct_ppo']['balanced_scenarios']=True
        seen=set();profiles=[]
        def manifest(path,split,anchors,count,distance,degrees,seed):
            rr=np.random.default_rng(seed);cases=[]
            for attempt in range(count*400):
                row=perturb(anchors[len(cases)%len(anchors)],rr,distance,degrees)
                signature=tuple(round(row['state'][k],8) for k in ('x','y','yaw'))+(row['bay_index'],)
                if signature in seen or not valid_reset(env,row):continue
                seen.add(signature);row['randomize_guard']=True
                if len(cases)%4==0:row['initial_wire_gear']=1
                cases.append(dict(name=f'{split}_{seed}_{len(cases):04d}',stage=3,seed=seed+len(cases),options=row))
                if len(cases)==count:break
            if len(cases)!=count:raise ValueError('Cannot generate independent physical evaluation starts')
            write_json(path,dict(split=split,cases=cases));return cases
        for n,(name,distance,degrees) in enumerate([('nearby',.2,3.),('wider',1.,10.),('broad',3.,30.)]):
            folder=root/name;folder.mkdir()
            manifest(folder/'validation.json','validation',focus_rows,100,distance,degrees,160000000+n*10000)
            manifest(folder/'held_out.json','held_out',focus_rows,100,distance,degrees,170000000+n*10000)
            rule=dict(schema='parking_generalization_v1',focus_target=focus,position_jitter_m=distance,
                yaw_jitter_deg=degrees,rehearsal_position_jitter_m=.2,rehearsal_yaw_jitter_deg=3.,
                park_start_probability=.25,guard_surrogate=True,live_speed_deadband_mps=.01)
            profiles.append(dict(name=name,target_ids=[focus],start_bank=str(root/'focus_starts.json'),
                validation=str(folder/'validation.json'),held_out=str(folder/'held_out.json'),
                simulation=dict(horizon=180.),generalization_training=rule))
        # Separate ordinary/parallel retention cases, never used as training anchors.
        retained=[]
        for target in ids:
            anchors=[r for r in rehearsal if c['layout']['bays'][r['bay_index']]['id']==target]
            retained+=manifest(root/f'retention_{target}.json','validation',anchors,3,.08,2.,180000000+len(retained)*1000)
        write_json(root/'retention.json',dict(split='validation',cases=retained))
        c['auto_training']=dict(profiles=profiles,custom_curriculum=True,case_mode='curriculum',
            max_rounds=None,steps_per_round=2048,promotion_success=.8,promotion_target_success=.8,
            promotion_checks=2,retention_success=.8,retention_manifests=[str(root/'retention.json')],
            retention_cases_per_profile=12,plateau_rounds=5,plateau_action='report',stop_on_plateau=False,
            zero_success_stop_rounds=0,steering_limit_stop_rounds=0,resume_strategy='latest',
            validate_baseline=True,protect_validated_policy=True,accumulate_updates=True,
            rollback_after_bad_rounds=3,rollback_success_drop=0.,rollback_retention_drop=0.,
            selection_metric='clean_success_rate',selection_retention_guard=True,selection_retention_drop=0.,
            selection_retention_per_target=True,retention_relative_to_baseline=True,
            max_line_violation_rate=.1,stop_on_target=False,method_start_timesteps=meta['timesteps'])
        c['speed_profile_training']=dict(warm_start=str(root/'warm_start'))
        apply_profile(c,profiles[0]);c['training']['stop_file']=str(root/'STOP')
        if fingerprint(c)!=fingerprint(original):raise ValueError('Existing policy input/action contract changed')
        shutil.copytree(source,root/'warm_start')
        (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
        write_json(root/'provenance.json',dict(source=str(source),source_timesteps=meta['timesteps'],
            source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},
            focus_anchors=len(focus_rows),recovery_anchors=len(recovery),rehearsal_anchors=len(rehearsal),
            rehearsal_targets=ids,rejected_resets=rejected,validation_per_stage=100,held_out_per_stage=100,
            continual_resampling=True,reward_unchanged=c['reward']==original['reward'],
            physical_geometry_unchanged=c['vehicle']==original['vehicle'],input_action_contract_unchanged=True,
            normalization='Copied and frozen; no action/value head reset',
            guard_ranges='ACK 20–80ms; dwell .8–1s; launch .08–.1m/s, acceleration .16–.24m/s2',
            guard_scope='Offline response surrogate, not a claim of exact MORAI physics',
            live_deployment_changed=False,vehicle_commands_sent=False))
        return root/'config.yaml'
    finally:env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);p.add_argument('--source',default=str(SOURCE))
    p.add_argument('--launch-existing',action='store_true',help='Launch a prepared project in a new controller directory')
    args=p.parse_args()
    if args.launch_existing:launch(args.output)
    else:print(build(args.output,args.source),flush=True)


def launch(project):
    import fcntl
    import os
    import subprocess
    import sys
    import tempfile
    import psutil
    from .parking_curriculum import STATE,alive,inhibit_sleep
    from .auto_train import atomic_json
    project=Path(project).resolve();config=load_config(project/'config.yaml')
    if config.get('generalization_training',{}).get('schema')!='parking_generalization_v1':
        raise ValueError('Not a prepared generalization project')
    STATE.mkdir(parents=True,exist_ok=True)
    with (STATE/'launcher.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        job_path=STATE/'job.json';old=json.loads(job_path.read_text()) if job_path.exists() else None
        if old and alive(old):raise ValueError('Another learner is running; preserve it instead of launching a duplicate')
        saved=project/'before_activation';saved.mkdir(exist_ok=False)
        for name in ('job.json','training_project.json','viewer_job.json','latest_controller.json'):
            p=STATE/name
            if p.exists():shutil.copy2(p,saved/name)
        controller=Path(tempfile.mkdtemp(prefix='parking_generalization_',dir=STATE.parent))
        config['training']['stop_file']=str(controller/'STOP')
        path=controller/'launch_config.yaml';path.write_text(yaml.safe_dump(config,sort_keys=False))
        resume=project/'warm_start'
        command=[sys.executable,'-m','parking_rl.parking_curriculum','run','--config',str(path),
            '--output',str(controller),'--resume',str(resume)]
        command,inhibited=inhibit_sleep(command)
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (controller/'controller.log').open('w') as stream:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,
                start_new_session=True)
        psutil.Process(process.pid).nice(10)
        job=dict(pid=process.pid,created_at=psutil.Process(process.pid).create_time(),controller=str(controller),
            command=command,sleep_inhibited=inhibited,scope='Offline generalization branch; no MORAI vehicle commands')
        atomic_json(job_path,job);atomic_json(STATE/'latest_controller.json',dict(controller=str(controller)))
        atomic_json(STATE/'training_project.json',dict(config=str(project/'config.yaml'),initial_bundle=str(resume)))
        atomic_json(project/'activation.json',job)
        print(json.dumps(job,indent=2),flush=True)


if __name__=='__main__':main()
