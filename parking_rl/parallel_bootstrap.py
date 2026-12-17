"""Verified 3km/h demonstrations and an explicitly staged parking curriculum.

Final alignment starts are partial tasks. Only outside-bay trajectories count
as complete parking demonstrations. The reference is used offline for labels.
"""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from .env import load_config
from .learning import fingerprint,demonstration_weights
from .parallel_transfer import ParallelExpert,inherited_start,replay_expert


def pose_key(options):
    return tuple(round(float(options['state'][k]),8)for k in ('x','y','yaw','gear'))


def collect_one(config,recipe):
    expert=ParallelExpert(config['parallel_transfer']['teacher_bundle'],config)
    row=copy.deepcopy(recipe)
    try:
        if recipe['scope']=='final_alignment':
            expert.plan=dict(initial=[.55,0.,0.],segments=[dict(pose=[0.,0.,0.],
                distance=.55,direction=-1,curvature=0.)])
        options=inherited_start(config,recipe['target'],expert.plan,-1,dx=recipe['dx'],
            start_index=recipe['start_index'],outside_only=recipe['scope']=='whole_maneuver')
        options['start_kind']='parallel_'+recipe['scope']
        result,x,y,rewards=replay_expert(expert,config,options,-1,recipe['speed'],recipe['seed'],
            start_index=recipe['start_index'])
        row.update(result,options=options,accepted=result['reason']=='success'and result['line_crossings']==0)
        return row,x,y,rewards
    except ValueError as error:
        row.update(accepted=False,error=str(error))
        return row,None,None,None
    finally:expert.close()


def build(config_path,output,workers=4):
    root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve previous work: use a new project')
    root.mkdir(parents=True);c=load_config(config_path);original=copy.deepcopy(c)
    c['reward']['idle']=-.1;c['simulation']['idle_grace_s']=3.
    c['training']['ent_coef']=.005
    exclusions={}
    for profile in c['auto_training']['profiles']:
        for field in ('validation','held_out'):
            p=Path(profile[field]);exclusions[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    reserved={pose_key(case['options'])for p in exclusions for case in json.loads(Path(p).read_text())['cases']}
    recipes=[]
    for scope in ('final_alignment','whole_maneuver'):
        for target,base,index in [('bay_26',.035,0),('bay_29',.025,3)]:
            if scope=='final_alignment':base=0.;index=0
            offsets=([-.08,-.04,0.,.04,.08],[-.06,-.02,.02,.06])if scope=='final_alignment'else ([-.02,-.01,0.,.01,.02],[-.015,-.005,.005,.015])
            for split,values in zip(('train','dev'),offsets):
                for offset in values:
                    recipes.append(dict(id=len(recipes),scope=scope,target=target,dx=base+offset,
                        start_index=index,speed=.2 if scope=='final_alignment'else .22,
                        split=split,seed=19500000+len(recipes)))
    accepted=[];attempts=[];seen=set()
    with ProcessPoolExecutor(max_workers=workers)as pool:
        jobs=[pool.submit(collect_one,c,r)for r in recipes]
        for job in as_completed(jobs):
            row,x,y,rewards=job.result()
            if row['accepted']:
                key=pose_key(row['options'])
                if key in reserved or key in seen:raise ValueError('Reserved or duplicate demonstration pose')
                seen.add(key);accepted.append((row,x,y,rewards))
            attempts.append(row)
            (root/'collection.json').write_text(json.dumps(sorted(attempts,key=lambda r:r['id']),indent=2)+'\n')
            print(json.dumps({k:v for k,v in row.items()if k not in ('options',)}),flush=True)
    for scope in ('final_alignment','whole_maneuver'):
        for split in ('train','dev'):
            for target in ('bay_26','bay_29'):
                if sum(r['scope']==scope and r['split']==split and r['target']==target for r,*_ in accepted)<2:
                    raise ValueError('Need >=2 verified train/dev episodes for every scope and target')
    anchors={}
    for name,scopes in [('alignment',('final_alignment',)),('combined',('final_alignment','whole_maneuver'))]:
        folder=root/name;folder.mkdir();ledger=[];splits={}
        for split in ('train','dev'):
            chosen=sorted((item for item in accepted if item[0]['split']==split and item[0]['scope']in scopes),key=lambda item:item[0]['id'])
            arrays={k:[]for k in ('observations','actions','rewards','episode_ids','scope_ids')}
            for eid,(row,x,y,rewards)in enumerate(chosen):
                for key,value in [('observations',x),('actions',y),('rewards',rewards),
                    ('episode_ids',np.full(len(y),eid,np.int64)),('scope_ids',np.full(len(y),row['scope']=='whole_maneuver',bool))]:arrays[key].append(value)
                ledger.append(dict(row,npz_episode_id=eid))
            arrays={key:np.concatenate(value)for key,value in arrays.items()}
            mask=arrays['scope_ids'];weights=np.ones(len(mask),float)/len(mask)
            if len(scopes)>1:weights=np.where(mask,.75/mask.sum(),.25/(~mask).sum())
            arrays['sampling_weights']=weights
            path=folder/(split+'.npz');np.savez_compressed(path,**arrays)
            splits[split]=dict(samples=len(mask),episodes=len(chosen),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                targets=sorted({row['target']for row,*_ in chosen}))
            if split=='train':
                event=demonstration_weights(arrays['observations'],arrays['actions'],c)
                coefficient=1./float(np.sum(event*weights))
        description=dict(preprocessing=fingerprint(c),episodes=ledger,splits=splits,
            source='Verified current-Gym teacher trajectories; never a standalone neural-policy result',
            source_teacher=c['parallel_transfer']['teacher_bundle'],
            source_teacher_sha256=hashlib.sha256((Path(c['parallel_transfer']['teacher_bundle'])/'model.zip').read_bytes()).hexdigest(),
            scopes=list(scopes),exclusion_manifests=exclusions,geometry_and_success_checks_unchanged=True)
        (folder/'dataset.json').write_text(json.dumps(description,indent=2)+'\n')
        anchors[name]=dict(dataset=str(folder),sha256=splits['train']['sha256'],steps=32 if name=='alignment'else 16,
            batch_size=256,coefficient=coefficient,action_weights=[1.,2.],use_sampling_weights=True)
    files={}
    for name,scope in [('alignment','final_alignment'),('whole','whole_maneuver')]:
        train=[copy.deepcopy(row['options'])for row,*_ in accepted if row['scope']==scope and row['split']=='train']
        dev=[row for row,*_ in accepted if row['scope']==scope and row['split']=='dev']
        bank=root/('starts_'+name+'.json');bank.write_text(json.dumps(dict(starts=train,scope=scope),indent=2)+'\n')
        manifest=root/('validation_'+name+'.json');manifest.write_text(json.dumps(dict(split='validation',
            scope='Partial final-alignment curriculum only; not full parking'if name=='alignment'else 'Complete parking from verified outside approaches; not original broad benchmark',
            cases=[dict(name=name+'_dev_'+str(row['id']),seed=row['seed'],stage=3,options=row['options'])for row in dev]),indent=2)+'\n')
        files[name]=(str(bank),str(manifest))
    base_profile=copy.deepcopy(original['auto_training']['profiles'][0]);targets=['bay_26','bay_29']
    original_bank=copy.deepcopy(original['direct_ppo']['training_starts'])
    parallel_targets=[b['id']for b in c['layout']['bays']if b.get('parking_style')=='parallel'and b['id']in base_profile['target_ids']]
    parallel_bank=root/'starts_parallel_original.json';parallel_bank.write_text(json.dumps(dict(starts=[row for row in original_bank if c['layout']['bays'][row['bay_index']]['id']in parallel_targets]),indent=2)+'\n')
    original_valid=json.loads(Path(base_profile['validation']).read_text());parallel_valid=root/'validation_parallel_original.json'
    parallel_valid.write_text(json.dumps(dict(split='validation',scope='Unchanged original parallel benchmark',cases=[row for row in original_valid['cases']if c['layout']['bays'][row['options']['bay_index']]['id']in parallel_targets]),indent=2)+'\n')
    profiles=[]
    for name in ('alignment','whole'):
        profile=copy.deepcopy(base_profile);profile.update(name='parallel_'+name+'_curriculum',target_ids=targets,
            start_bank=files[name][0],validation=files[name][1],demonstration_anchor=anchors['alignment'if name=='alignment'else 'combined'])
        profiles.append(profile)
    p=copy.deepcopy(base_profile);p.update(name='parallel_original_four_bays',target_ids=parallel_targets,
        start_bank=str(parallel_bank),validation=str(parallel_valid),demonstration_anchor=anchors['combined']);profiles.append(p)
    p=copy.deepcopy(base_profile);p.update(name='mixed_original_twenty_one_bays',demonstration_anchor=anchors['combined']);profiles.append(p)
    c['auto_training'].update(profiles=profiles,custom_curriculum=True,case_mode='curriculum',start_profile=0,
        steps_per_round=4096,resume_best={},resume_stale_rounds=0,resume_promotion_streak=0,
        retention_manifests=[],comparison_manifests=[],retention_cases_per_profile=20,
        protect_validated_policy=True,accumulate_updates=True,validate_baseline=True,promotion_checks=2)
    c['training']['demonstration_anchor']=anchors['alignment']
    c['parallel_bootstrap']=dict(scope='Staged training; alignment-stage success is not full-parking success',
        source_config=str(Path(config_path).resolve()),teacher_used_only_offline=True,
        original_full_validation=str(Path(base_profile['validation']).resolve()),accepted_trajectories=len(accepted))
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    report=dict(accepted=len(accepted),attempts=len(attempts),per_scope={scope:sum(row['scope']==scope for row,*_ in accepted)for scope in ('final_alignment','whole_maneuver')},
        vehicle_unchanged=c['vehicle']==original['vehicle'],layout_unchanged=c['layout']==original['layout'],
        speed_profile_unchanged=c['simulation']['maneuver_speed_profile']==original['simulation']['maneuver_speed_profile'],
        observation_action_contract_unchanged=fingerprint(c)==fingerprint(original),idle_rate_per_s=-.1,idle_grace_s=3.,entropy_coefficient=.005)
    (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();print(json.dumps(build(a.config,a.output,a.workers),indent=2))


if __name__=='__main__':main()
