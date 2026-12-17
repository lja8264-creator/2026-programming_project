"""Merge verified ordinary and parallel demonstrations without changing splits."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from .env import load_config
from .learning import fingerprint


def merge(config_path,ordinary_path,output):
    root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve existing replay buffers: choose a new output')
    c=load_config(config_path);ordinary=Path(ordinary_path);normal=json.loads((ordinary/'dataset.json').read_text())
    if normal['preprocessing']!=fingerprint(c):raise ValueError('Ordinary replay contract differs')
    root.mkdir(parents=True);made={};reports={}
    for profile in c['auto_training']['profiles']:
        # YAML aliases can share the same anchor object across profiles.
        # Detach it before changing paths, so later profiles still identify
        # their original source buffer correctly.
        anchor=copy.deepcopy(profile.get('demonstration_anchor'))
        if not anchor:continue
        profile['demonstration_anchor']=anchor
        parallel=Path(anchor['dataset']);key=str(parallel.resolve())
        if key not in made:
            description=json.loads((parallel/'dataset.json').read_text())
            if description['preprocessing']!=fingerprint(c):raise ValueError('Parallel replay contract differs')
            folder=root/('alignment_and_ordinary'if 'alignment'in parallel.name else'combined_and_ordinary');folder.mkdir()
            metadata=dict(source='Fresh physically verified 3km/h demonstrations; no unverified old action reuse',
                preprocessing=fingerprint(c),pool_names={'0':'parallel','1':'ordinary'},
                source_datasets=[str(parallel.resolve()),str(ordinary.resolve())],episodes=[],splits={})
            for split in ['train','dev']:
                for src,desc in [(parallel,description),(ordinary,normal)]:
                    if hashlib.sha256((src/(split+'.npz')).read_bytes()).hexdigest()!=desc['splits'][split]['sha256']:
                        raise ValueError('Demonstration file changed')
                with np.load(parallel/(split+'.npz'))as d:pa={k:d[k].copy()for k in d.files}
                with np.load(ordinary/(split+'.npz'))as d:oa={k:d[k].copy()for k in d.files}
                np_,no=len(pa['actions']),len(oa['actions']);offset=int(pa['episode_ids'].max())+1
                arrays={k:np.concatenate([pa[k],oa[k]])for k in ['observations','actions','rewards']}
                arrays['episode_ids']=np.r_[pa['episode_ids'],oa['episode_ids']+offset]
                arrays['pool_ids']=np.r_[np.zeros(np_,np.int64),np.ones(no,np.int64)]
                arrays['is_transferred']=arrays['pool_ids'].astype(bool)
                arrays['scope_ids']=np.r_[pa.get('scope_ids',np.zeros(np_,bool)),np.ones(no,bool)]
                # Keep the parallel buffer's partial/full mixture, and balance
                # the ordinary source by target instead of trajectory duration.
                pw=pa.get('sampling_weights',np.full(np_,1/np_));target_ids=np.empty(no,object)
                for row in normal['episodes']:
                    if row['split']==split:target_ids[oa['episode_ids']==row['npz_episode_id']]=row['result']['target_id']
                targets=sorted(set(target_ids));ow=np.zeros(no,float)
                for target in targets:
                    mask=target_ids==target;ow[mask]=1./(len(targets)*mask.sum())
                arrays['sampling_weights']=np.r_[.5*pw/pw.sum(),.5*ow]
                path=folder/(split+'.npz');np.savez_compressed(path,**arrays)
                for pool,desc,shift in [(0,description,0),(1,normal,offset)]:
                    for row in desc['episodes']:
                        if row['split']!=split:continue
                        copied=copy.deepcopy(row);copied.update(source_episode_id=row['id'],id=len(metadata['episodes']),
                            pool_id=pool,npz_episode_id=row['npz_episode_id']+shift)
                        metadata['episodes'].append(copied)
                metadata['splits'][split]=dict(samples=len(arrays['actions']),episodes=len(set(pa['episode_ids']))+len(set(oa['episode_ids'])),
                    parallel_samples=np_,ordinary_samples=no,ordinary_targets=targets,
                    pool_sampling_mass={'parallel':.5,'ordinary':.5},sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (folder/'dataset.json').write_text(json.dumps(metadata,indent=2)+'\n')
            made[key]=folder;reports[folder.name]=metadata['splits']
        folder=made[key];description=json.loads((folder/'dataset.json').read_text())
        anchor.update(dataset=str(folder),sha256=description['splits']['train']['sha256'],
            coefficient=1.,use_sampling_weights=True,normalize_event_weights_by_pool=True)
    c['training']['demonstration_anchor']=copy.deepcopy(c['auto_training']['profiles'][0]['demonstration_anchor'])
    c['ordinary_skill_transfer']=dict(source_config=str(Path(config_path).resolve()),ordinary_dataset=str(ordinary.resolve()),
        buffer_mass={'parallel':.5,'ordinary':.5},old_buffers_preserved=True,
        inference='Unchanged neural policy only; reference plans generate offline labels')
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False));(root/'buffers.json').write_text(json.dumps(reports,indent=2)+'\n')
    return c
