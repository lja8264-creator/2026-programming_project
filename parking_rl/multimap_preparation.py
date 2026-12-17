"""Training-only successful labels and separate fixed multi-map evaluations."""
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .env import load_config
from .generalization_maps import map_config,digest
from .generalization_env import GeneralizationParkingEnv
from .multimap_env import MultiMapParkingEnv
from .geometry import rotation,wrap,contained,intersects,box
from .model import footprint
from .learning import write_json
from .ordinary_transfer import reference_action
from .parallel_refinement import terminal_command


def pose_key(options):
    return (options.get('map_key','main'),options['bay_index'],
            *(round(float(options['state'][k]),7)for k in ('x','y','yaw','speed','steer','gear')))


def validation_manifests(config,root):
    root=Path(root);env=MultiMapParkingEnv(config);seen=set();manifests={}
    try:
        for stage in range(4):
            cases=[]
            for entry in env.entries.values():
                if entry['split']=='held_out':continue
                env._install_map(entry['key']);ids=env._read_map(entry['key'])['target_ids']
                if entry['key']=='main':selected=ids;repeats=2
                else:
                    groups=[[k for k in ids if (next(b for b in env.config['layout']['bays']if b['id']==k).get('parking_style')=='parallel'
                        if group==2 else k.startswith('angled_')if group==1 else not k.startswith('angled_')and next(b for b in env.config['layout']['bays']if b['id']==k).get('parking_style')!='parallel')]
                        for group in range(3)]
                    selected=[g[(stage+int(entry.get('seed')or 0))%len(g)]for g in groups];repeats=2 if entry['split']=='train'else 4
                for target in selected:
                    index=next(i for i,b in enumerate(env.config['layout']['bays'])if b['id']==target)
                    for repeat in range(repeats):
                        seed=300000000+stage*1000000+len(cases)*1000
                        for attempt in range(512):
                            env.map_rng=np.random.default_rng(seed+attempt)
                            options=env._sample_options(index,stage);options['map_key']=entry['key']
                            signature=pose_key(options)
                            if signature in seen:continue
                            try:env.reset(seed=seed,options=options)
                            except ValueError as error:
                                if 'Requested start is invalid/colliding/outside'not in str(error):raise
                                continue
                            if env.parking_geometry():continue
                            if stage==3 and intersects(footprint(env.state,env.c),box(env.bay)):continue
                            seen.add(signature);cases.append(dict(name=f"stage{stage}_{entry['key']}_{target}_{repeat}",stage=3,seed=seed,
                                task_group='parallel'if env.bay.get('parking_style')=='parallel'else'angled'if target.startswith('angled_')else'ordinary',
                                map_key=entry['key'],map_split=entry['split'],curriculum_stage=stage,options=options));break
                        else:raise RuntimeError('Cannot create independent evaluation pose: '+str((stage,entry['key'],target)))
            path=root/f'validation_stage_{stage}.json';write_json(path,dict(split='validation',cases=cases))
            manifests[stage]=str(path.resolve())
        # Test geometries stay out of training, demos, normalization and all
        # automatic curriculum/model-selection checks.
        write_json(root/'split_audit.json',dict(validation_cases=sum(len(json.loads(Path(p).read_text())['cases'])for p in manifests.values()),
            unique_validation_poses=len(seen),held_out_maps=[e['key']for e in env.entries.values()if e['split']=='held_out'],
            test_maps_used_for_training_or_model_selection=False))
    finally:env.close()
    return manifests,seen


def collect_finish_demos(config,root,reserved,per_target=4):
    root=Path(root);env=MultiMapParkingEnv(config);accepted=[];attempts=[];seen=set(reserved)
    try:
        entries=[e for e in env.entries.values()if e['split']=='train']
        for map_number,entry in enumerate(entries):
            env._install_map(entry['key'])
            for target in env._read_map(entry['key'])['target_ids']:
                index=next(i for i,b in enumerate(env.config['layout']['bays'])if b['id']==target)
                successful=0
                for attempt in range(per_target*40):
                    seed=400000000+map_number*1000000+index*10000+attempt*107
                    env.map_rng=np.random.default_rng(seed);options=env._sample_options(index,0);options['map_key']=entry['key']
                    if pose_key(options)in seen:continue
                    seen.add(pose_key(options))
                    try:obs,info=env.reset(seed=seed,options=options)
                    except ValueError as error:
                        if 'Requested start is invalid/colliding/outside'not in str(error):raise
                        continue
                    if env.parking_geometry():continue
                    observations=[];actions=[];rewards=[];stops=[]
                    for step in range(150):
                        p,a=env.errors();margin=env.sim['containment_margin']+env.bay.get('boundary_line_width',0.)/2
                        # Privileged offline teacher: brake only when the actual
                        # unchanged success pose is reached. The policy still
                        # receives the ordinary noisy observation, never pose labels.
                        ready=(p<=env.sim['success_position']and a<=env.sim['success_angle']and env.state.gear==-1
                            and contained(footprint(env.state,env.c),env.bay,margin))
                        command=np.zeros(2,np.float32)if ready else terminal_command(env)
                        if command is None:break
                        action=reference_action(env,command)
                        p,a=env.errors();margin=env.sim['containment_margin']+env.bay.get('boundary_line_width',0.)/2
                        final_stop=(p<=env.sim['success_position']and a<=env.sim['success_angle']and env.state.gear==-1
                            and contained(footprint(env.state,env.c),env.bay,margin)and abs(env.command_targets(action)[2])<.001)
                        observations.append(obs.copy());actions.append(action.copy());stops.append(final_stop)
                        obs,reward,term,trunc,info=env.step(action);rewards.append(reward)
                        if term or trunc:break
                    row=dict(map_key=entry['key'],target_id=target,scope='partial_finish',seed=seed,options=options,
                        split='dev'if successful%per_target==per_target-1 else'train',accepted=info['reason']=='success'and info['line_crossings']==0,
                        reason=info['reason'],line_crossings=info['line_crossings'],decisions=len(actions))
                    attempts.append(row)
                    if row['accepted']:
                        accepted.append((row,dict(observations=np.asarray(observations,np.float32),actions=np.asarray(actions,np.int64),
                            rewards=np.asarray(rewards,np.float32),terminal_stop=np.asarray(stops,bool))))
                        successful+=1
                    if successful>=per_target:break
                if successful<per_target:
                    write_json(root/'collection_failure.json',dict(map_key=entry['key'],target=target,attempts=attempts))
                    raise RuntimeError('Insufficient executed finish successes on '+entry['key']+'/'+target)
                write_json(root/'collection_progress.json',dict(accepted=len(accepted),attempts=len(attempts),last_map=entry['key'],last_target=target))
    finally:env.close()
    write_json(root/'collection_ledger.json',dict(attempts=attempts,accepted=len(accepted),
        coverage='Executed partial finish demonstrations; not evidence of full manoeuvre success'))
    return accepted


def merge_demonstrations(config,accepted,legacy_rules,output):
    root=Path(output);root.mkdir(parents=True,exist_ok=True);parts={'train':[],'dev':[]};ledger=[]
    for row,data in accepted:
        label='parallel'if row['target_id']in ['bay_23','bay_26','bay_29','bay_32']else'angled'if row['target_id'].startswith('angled_')else'ordinary'
        parts[row['split']].append((dict(row,family=label),data))
    for family,rule in legacy_rules.items():
        directory=Path(rule['dataset']);description=json.loads((directory/'dataset.json').read_text())
        for split in ['train','dev']:
            path=directory/f'{split}.npz'
            if not path.exists():continue
            with np.load(path)as archive:
                for eid in np.unique(archive['episode_ids']):
                    indexes=np.flatnonzero(archive['episode_ids']==eid)
                    metadata=next((r for r in description['episodes']if r.get('npz_episode_id')==int(eid)and r['split']==split),None)
                    if not metadata or not metadata.get('accepted')or metadata.get('reason')!='success'or metadata.get('line_crossings')!=0:raise ValueError('Unverified legacy demonstration')
                    data={k:archive[k][indexes].copy()for k in ['observations','actions','rewards']}
                    # Legacy labels remain useful for manoeuvres, but only newly
                    # executed final-stop states become hard safety anchors.
                    data['terminal_stop']=np.zeros(len(indexes),bool)
                    parts[split].append((dict(metadata,map_key='main',family=family,scope='legacy_verified_manoeuvre'),data))
    for split,episodes in parts.items():
        if not episodes:raise ValueError('Empty demonstration split')
        groups={}
        for row,data in episodes:groups[(row['map_key'],row['family'])]=groups.get((row['map_key'],row['family']),0)+1
        maps={row['map_key']for row,_ in episodes};aux=len(maps-{'main'})
        arrays={key:[]for key in ['observations','actions','rewards','terminal_stop','sampling_weights','returns']}
        episode_ids=[]
        for eid,(row,data)in enumerate(episodes):
            count=len(data['actions']);map_mass=.75 if row['map_key']=='main'else .25/max(1,aux)
            families=len({r['family']for r,_ in episodes if r['map_key']==row['map_key']})
            weight=map_mass/families/groups[(row['map_key'],row['family'])]/count
            returns=np.zeros(count,np.float32);total=0.
            for i in range(count-1,-1,-1):total=float(data['rewards'][i])+config['training']['gamma']*total;returns[i]=total
            for key in ['observations','actions','rewards','terminal_stop']:arrays[key].append(data[key])
            arrays['sampling_weights'].append(np.full(count,weight,np.float32));arrays['returns'].append(returns)
            episode_ids.extend([eid]*count);ledger.append(dict(row,merged_split=split,merged_episode_id=eid,samples=count))
        merged={k:np.concatenate(v)for k,v in arrays.items()};merged['episode_ids']=np.asarray(episode_ids,np.int32)
        np.savez_compressed(root/f'{split}.npz',**merged)
    write_json(root/'dataset.json',dict(episodes=ledger,physical_labels='Successful execution only; final-stop anchors from newly executed partial finish',
        train_sha256=hashlib.sha256((root/'train.npz').read_bytes()).hexdigest(),dev_sha256=hashlib.sha256((root/'dev.npz').read_bytes()).hexdigest(),
        held_out_maps_in_dataset=False))
    return root
