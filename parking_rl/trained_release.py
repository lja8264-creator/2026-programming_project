"""Freeze evaluated training checkpoints into the existing per-target runtime.

All stages are offline. No learner is started and no vehicle commands are sent.
"""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import shutil
import yaml
from .env import load_config
from .learning import fingerprint,fixed_cases,evaluation_result,write_json
from .policy_deployment import digest

FILES=('model.zip','config.yaml','metadata.json','vecnormalize.pkl')


def rank(m):
    error=m.get('mean_center_error_m')
    elapsed=m.get('mean_success_parking_time_s')
    return (m['clean_success_rate'],-m['collision_rate'],-m['line_violation_rate'],
            -m['out_of_bounds_rate'],-m['timeout_rate'],
            -error if error is not None else float('-inf'),
            -elapsed if elapsed is not None else float('-inf'))


def retained(new,old):
    return (new['attempts']==old['attempts'] and new['clean_success_rate']>=old['clean_success_rate']
            and new['collision_rate']<=old['collision_rate']
            and new['line_violation_rate']<=old['line_violation_rate'])


def runtime_config(source,parent,target,label):
    c=copy.deepcopy(source)
    if c['vehicle']!=parent['vehicle']:
        raise ValueError('Vehicle calibration differs from installed parking function')
    for key in ('world_origin','world_yaw','world_frame','paint_lines','aisle_polygons'):
        if c['layout'].get(key)!=parent['layout'].get(key):
            raise ValueError('Parking map/frame differs: '+key)
    if [b['id']for b in c['layout']['bays']]!=[b['id']for b in parent['layout']['bays']]:
        raise ValueError('Parking target indices differ')
    for new,old in zip(c['layout']['bays'],parent['layout']['bays']):
        if any(new.get(key)!=old.get(key)for key in ('x','y','yaw','width','depth','polygon')):
            raise ValueError('Parking target geometry differs: '+new['id'])
    # Training failures are not new runtime braking rules. Keep the installed
    # runtime overrides explicitly and evaluate this exact execution profile.
    for key in ('auto_training','training_maneuver_limits','training_rehearsal'):
        c.pop(key,None)
    c['training'].pop('demonstration_anchor',None);c['training'].pop('stop_file',None)
    direct=dict(target_ids=[target],required_observation_inputs=len(fingerprint(c)['names']),
        runtime_policy_label=label,live_deployment_accepted=False,
        scope='Frozen trained PPO, selected on finite validation; MORAI parking success unverified')
    for key in ('live_map_region_veto','live_speed_deadband_mps','start_admission'):
        if key in parent['direct_ppo']:direct[key]=copy.deepcopy(parent['direct_ppo'][key])
    c['direct_ppo']=direct
    from .direct_live import live_speed_deadband,map_region_veto
    live_speed_deadband(c);map_region_veto(c)
    if fingerprint(c)!=fingerprint(source):raise ValueError('Runtime policy contract changed')
    return c


def snapshot(controller,parent,root):
    controller=Path(controller);parent=Path(parent);root=Path(root)
    if (root/'candidates.json').exists():raise ValueError('Preserve existing release candidates')
    installed=json.loads((parent/'deployment.json').read_text());catalog=load_config(parent/'catalog.yaml')
    best={}
    for run in sorted(controller.glob('round_*'),key=lambda p:int(p.name.split('_')[1])):
        path=run/'prior_profiles_validation.json'
        if not path.exists()or not(run/'final/metadata.json').exists():continue
        report=json.loads(path.read_text())
        for target,m in report['targets'].items():
            bay=next(b for b in catalog['layout']['bays']if b['id']==target)
            # These reports include parallel FINAL ALIGNMENT retention cases.
            # They must never select a full-parking runtime policy.
            if bay.get('parking_style')=='parallel'or m['clean_success_rate']<=0:continue
            if target not in best or rank(m)>rank(best[target][1]):best[target]=(run,m)
    candidates={}
    for target,(run,metrics)in sorted(best.items()):
        label='trained_'+target;folder=root/'candidates'/label;folder.mkdir(parents=True)
        source=run/'final';meta=json.loads((source/'metadata.json').read_text())
        if digest(source/'model.zip')!=meta['model_sha256']:raise ValueError('Training checkpoint hash differs')
        if meta['preprocessing']!=fingerprint(load_config(source/'config.yaml')):
            raise ValueError('Training checkpoint configuration differs')
        shutil.copytree(source,folder/'policy')
        parent_policy=installed['policies'][installed['targets'][target]['policy']]
        c=runtime_config(load_config(source/'config.yaml'),load_config(parent/parent_policy['config']),target,label)
        runtime=folder/'runtime.yaml';runtime.write_text(yaml.safe_dump(c,sort_keys=False))
        candidates[label]=dict(target=target,source=str(source.resolve()),bundle=str((folder/'policy').resolve()),
            config=str(runtime.resolve()),training_validation=metrics,timesteps=meta['timesteps'])
    write_json(root/'candidates.json',candidates)
    write_json(root/'snapshot.json',dict(parent=str(parent.resolve()),controller=str(controller.resolve()),
        targets=len(candidates),selection_uses_validation_only=True,commands_sent=False))
    return candidates


def evaluate_parent(parent,cases,output,workers):
    from .parallel_evaluation import evaluate_bundle
    from .direct_live import LiveParkingEnv
    parent=Path(parent);root=Path(output);root.mkdir(parents=True,exist_ok=False)
    record=json.loads((parent/'deployment.json').read_text());catalog=load_config(parent/'catalog.yaml');rows=[]
    for label,policy in record['policies'].items():
        selected=[case for case in cases if record['targets'][catalog['layout']['bays'][case['options']['bay_index']]['id']]['policy']==label]
        if not selected:continue
        report=evaluate_bundle(parent/policy['bundle'],load_config(parent/policy['config']),selected,
            workers=workers,progress_file=root/(label+'_progress.json'),deterministic=True,
            stage_limit=3,env_factory=LiveParkingEnv)
        write_json(root/(label+'.json'),report);rows.extend(report['episodes'])
    result=evaluation_result(rows,catalog)
    result.update(commands_sent=False,execution_profile='Installed runtime including deadband/map overrides')
    write_json(root/'evaluation.json',result);return result


def evaluate_candidates(root,cases,workers):
    from .parallel_evaluation import evaluate_bundle
    from .direct_live import LiveParkingEnv
    root=Path(root);candidates=json.loads((root/'candidates.json').read_text())
    for label,item in candidates.items():
        out=root/'validation'/label;out.mkdir(parents=True,exist_ok=False);c=load_config(item['config'])
        selected=[case for case in cases if c['layout']['bays'][case['options']['bay_index']]['id']==item['target']]
        report=evaluate_bundle(item['bundle'],c,selected,workers=workers,progress_file=out/'progress.json',
            deterministic=True,stage_limit=3,env_factory=LiveParkingEnv)
        report.update(commands_sent=False,execution_profile='Exact frozen runtime profile')
        write_json(out/'evaluation.json',report)
        print(label,report['aggregate']['clean_success_rate'],flush=True)


def build(parent,reports,output):
    parent=Path(parent);reports=Path(reports);root=Path(output)
    if root.exists():raise ValueError('Preserve existing releases: choose a new output')
    old=json.loads((parent/'deployment.json').read_text());base=json.loads((reports/'baseline/evaluation.json').read_text())
    candidates=json.loads((reports/'candidates.json').read_text());routes={};selected={}
    for target,prior in old['targets'].items():
        baseline=base['targets'][target];route=dict(policy=prior['policy'],validation=baseline,
            previous_validation=baseline,selection='Keep installed policy unless evaluated trained candidate retains this target')
        item=next(((label,spec)for label,spec in candidates.items()if spec['target']==target),None)
        if item:
            label,spec=item;new=json.loads((reports/'validation'/label/'evaluation.json').read_text())['targets'][target]
            if retained(new,baseline)and rank(new)>rank(baseline):
                route.update(policy=label,validation=new,selection='Trained candidate improves this target without validation regression')
                selected[label]=spec
        routes[target]=route
    root.mkdir(parents=True);policies={}
    for label in sorted({r['policy']for r in routes.values()}):
        folder=root/'policies'/label;folder.mkdir(parents=True)
        if label in selected:
            spec=selected[label];source_bundle=Path(spec['bundle']);source_runtime=Path(spec['config']);origin=spec['source']
        else:
            spec=old['policies'][label];source_bundle=parent/spec['bundle'];source_runtime=parent/spec['config'];origin=str(source_bundle.resolve())
        shutil.copytree(source_bundle,folder/'policy');shutil.copy2(source_runtime,folder/'runtime.yaml')
        bundle=folder/'policy';runtime=folder/'runtime.yaml';meta=json.loads((bundle/'metadata.json').read_text())
        if digest(bundle/'model.zip')!=meta['model_sha256']:raise ValueError('Copied policy hash differs')
        policies[label]=dict(bundle=str(bundle.relative_to(root)),config=str(runtime.relative_to(root)),
            config_sha256=digest(runtime),sha256={name:digest(bundle/name)for name in FILES},
            source=origin,timesteps=meta['timesteps'],inputs=len(meta['preprocessing']['names']))
    catalog=load_config(parent/'catalog.yaml')
    catalog['direct_ppo']=dict(target_ids=list(routes),live_deployment_accepted=False,
        runtime_profile_per_target=True,
        scope='Catalog defines target geometry only; deployment.json selects each frozen runtime/model')
    catalog_path=root/'catalog.yaml';catalog_path.write_text(yaml.safe_dump(catalog,sort_keys=False))
    rows=[row for row in base['episodes']if routes[row['target_id']]['policy']not in selected]
    for label in selected:
        rows.extend(json.loads((reports/'validation'/label/'evaluation.json').read_text())['episodes'])
    cohort=lambda values:Counter((r['case'],r['seed'],r['target_id'])for r in values)
    if cohort(rows)!=cohort(base['episodes']):raise ValueError('Release validation cohort changed')
    combined=evaluation_result(rows,catalog)
    combined.update(commands_sent=False,scope='Validation used for frozen target selection; not held-out evidence')
    write_json(reports/'selected_validation.json',combined)
    write_json(root/'deployment.json',dict(format=1,catalog_sha256=digest(catalog_path),policies=policies,targets=routes,
        parent=str(parent.resolve()),evaluation_source=str(reports.resolve()),commands_sent=False,route_generation=False,
        scope='Validation-selected learned policies; does not certify MORAI success',
        validation_before=base['aggregate'],validation_after=combined['aggregate'],
        runtime_overrides='Parent map-region/deadband settings preserved; no new braking policy'))
    return dict(updated_targets=[k for k,v in routes.items()if v['policy']in selected],retained_targets=[k for k,v in routes.items()if v['policy']not in selected])


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    s=sub.add_parser('snapshot');s.add_argument('--controller',required=True);s.add_argument('--parent',required=True);s.add_argument('--output',required=True)
    for name in ['baseline','candidates']:
        s=sub.add_parser(name);s.add_argument('--reports',required=True);s.add_argument('--cases',required=True);s.add_argument('--workers',type=int,default=4)
        if name=='baseline':s.add_argument('--parent',required=True)
    s=sub.add_parser('build');s.add_argument('--parent',required=True);s.add_argument('--reports',required=True);s.add_argument('--output',required=True)
    s=sub.add_parser('audit');s.add_argument('--release',required=True);s.add_argument('--cases',required=True);s.add_argument('--output',required=True);s.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.mode=='snapshot':print(snapshot(a.controller,a.parent,a.output).keys())
    elif a.mode=='baseline':evaluate_parent(a.parent,fixed_cases(a.cases),Path(a.reports)/'baseline',a.workers)
    elif a.mode=='candidates':evaluate_candidates(a.reports,fixed_cases(a.cases),a.workers)
    elif a.mode=='build':print(build(a.parent,a.reports,a.output))
    else:evaluate_parent(a.release,fixed_cases(a.cases),a.output,a.workers)


if __name__=='__main__':main()
