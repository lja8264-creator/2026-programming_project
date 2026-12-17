"""Physically replay faster demonstrations; keep verified originals on failure."""
import argparse
import copy
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from .env import load_config
from .learning import fingerprint
from .ordinary_transfer import transfer_one
from .parallel_transfer import ParallelExpert,replay_expert


def faster(result,original):
    return (result.get('reason')=='success' and result.get('line_crossings')==0
            and result['elapsed']<=.85*original['elapsed'])


def collect_one(job):
    config,kind,row=job
    old=row.get('result',row)
    if kind=='ordinary':
        item=dict(row,path=row['source_path'])
        result,x,y,rewards=transfer_one(config,item,(.5,.4,.32))
        if result['accepted'] and faster(result['result'],old):
            result['pace_previous_seconds']=old['elapsed'];result['pace_faster']=True
            return kind,result,x,y,rewards
    elif row['scope']=='whole_maneuver':
        expert=ParallelExpert(config['parallel_transfer']['teacher_bundle'],config)
        try:
            for speed in (.4,.32,.28):
                result,x,y,rewards=replay_expert(expert,config,row['options'],row['side'],speed,
                    row['seed'],start_index=row['start_index'])
                if faster(result,old):
                    item=copy.deepcopy(row);item.update(result)
                    item.update(pace_previous_seconds=old['elapsed'],pace_faster=True)
                    return kind,item,x,y,rewards
        finally:expert.close()
    result=copy.deepcopy(row);result['pace_faster']=False
    return kind,result,None,None,None


def assemble(config,kind,source,items,output):
    source=Path(source);description=json.loads((source/'dataset.json').read_text())
    output.mkdir();metadata=dict(source='Fresh faster clean replays with unchanged verified fallback',
        preprocessing=fingerprint(config),source_dataset=str(source.resolve()),episodes=[],splits={})
    for split in ['train','dev']:
        path=source/(split+'.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=description['splits'][split]['sha256']:
            raise ValueError('Pace source file changed')
        with np.load(path)as d:old={k:d[k].copy()for k in d.files}
        arrays={k:[]for k in ['observations','actions','rewards','episode_ids']}
        if kind=='parallel':arrays['scope_ids']=[]
        chosen=sorted([item for item in items if item[0]['split']==split],key=lambda item:item[0]['id'])
        for eid,(row,x,y,rewards)in enumerate(chosen):
            if x is None:
                mask=old['episode_ids']==row['npz_episode_id']
                x,y,rewards=[old[k][mask]for k in ['observations','actions','rewards']]
            saved=copy.deepcopy(row);saved.update(npz_episode_id=eid,samples=len(y))
            metadata['episodes'].append(saved)
            for k,a in [('observations',x),('actions',y),('rewards',rewards),('episode_ids',np.full(len(y),eid,np.int64))]:arrays[k].append(a)
            if kind=='parallel':arrays['scope_ids'].append(np.full(len(y),row['scope']=='whole_maneuver',bool))
        arrays={k:np.concatenate(v)for k,v in arrays.items()}
        if kind=='parallel':
            scope=arrays['scope_ids'];arrays['sampling_weights']=(np.where(scope,.75/scope.sum(),.25/(~scope).sum())
                if scope.any()and(~scope).any()else np.full(len(scope),1/len(scope)))
        path=output/(split+'.npz');np.savez_compressed(path,**arrays)
        metadata['splits'][split]=dict(samples=len(arrays['actions']),episodes=len(chosen),
            faster_episodes=sum(row['pace_faster']for row,*_ in chosen),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (output/'dataset.json').write_text(json.dumps(metadata,indent=2)+'\n')
    (output/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    return metadata


def build(config_path,ordinary,parallel,output,workers=6):
    root=Path(output).resolve()
    if root.exists():raise ValueError('Preserve pace datasets: choose a new output')
    root.mkdir(parents=True);c=load_config(config_path);jobs=[];results={'ordinary':[],'parallel':[]}
    for kind,directory in [('ordinary',ordinary),('parallel',parallel)]:
        d=json.loads((Path(directory)/'dataset.json').read_text())
        if d['preprocessing']!=fingerprint(c):raise ValueError('Pace source contract differs')
        jobs.extend((c,kind,row)for row in d['episodes'])
    with ProcessPoolExecutor(max_workers=workers)as pool:
        futures=[pool.submit(collect_one,job)for job in jobs]
        for f in as_completed(futures):
            kind,row,x,y,r=f.result();results[kind].append((row,x,y,r))
            progress=dict(completed=sum(len(v)for v in results.values()),total=len(jobs),
                faster={k:sum(row['pace_faster']for row,*_ in v)for k,v in results.items()})
            (root/'progress.json').write_text(json.dumps(progress)+'\n');print(progress,flush=True)
    reports={}
    for kind,directory in [('ordinary',ordinary),('parallel',parallel)]:
        reports[kind]=assemble(c,kind,directory,results[kind],root/kind)['splits']
    # Alignment is retained exactly: no movement floor and no faster final hold.
    alignment=[item for item in results['parallel']if item[0]['scope']=='final_alignment']
    assemble(c,'parallel',parallel,alignment,root/'alignment')
    for i,profile in enumerate(c['auto_training']['profiles']):
        anchor=copy.deepcopy(profile['demonstration_anchor']);folder=root/('alignment'if i==0 else'parallel')
        anchor['dataset']=str(folder);anchor['sha256']=hashlib.sha256((folder/'train.npz').read_bytes()).hexdigest()
        profile['demonstration_anchor']=anchor
    from .ordinary_replay_mix import merge
    path=root/'base_config.yaml';path.write_text(yaml.safe_dump(c,sort_keys=False))
    merged=merge(path,root/'ordinary',root/'project')
    merged['parking_pace_training']=dict(source_config=str(Path(config_path).resolve()),
        minimum_teacher_time_reduction=.15,source_splits_preserved=True,
        actuator_caps_unchanged=True,no_minimum_command_speed=True,reports=reports)
    (root/'project/config.yaml').write_text(yaml.safe_dump(merged,sort_keys=False))
    (root/'report.json').write_text(json.dumps(reports,indent=2)+'\n')
    return reports


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--ordinary',required=True)
    p.add_argument('--parallel',required=True);p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=6)
    a=p.parse_args();print(build(a.config,a.ordinary,a.parallel,a.output,a.workers))


if __name__=='__main__':main()
