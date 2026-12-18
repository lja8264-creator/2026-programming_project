"""Warm start a boundary-recovery curriculum, evaluate it and preserve its source checkpoint."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.logger import configure

from parking_rl.env import load_config
from parking_rl.fresh_multimap_training import assessment, balanced_cases, write_config
from parking_rl.guarded_ppo import ActorUpdateGuard
from parking_rl.learning import load_policy, save_bundle, write_json, fixed_cases


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(project, archive):
    c = load_config(project/'config.yaml')
    rule = c['training']['stability_guard']
    c['multimap_training'].update(start_stage=2, boundary_recovery=dict(starts=str(project/'moving_starts.json'),
        sha256=digest(project/'moving_starts.json'), probability=.65))
    dataset = project/'imitation.npz'
    parts=[]
    for path, mass in [(project/'recovery.npz',.7),(archive/'new_samples.npz',.3)]:
        with np.load(path) as data:
            w=data['sampling_weights']
            parts.append((data['observations'],data['actions'],mass*w/w.sum()))
    np.savez_compressed(dataset,**{k:np.concatenate([p[i] for p in parts])
                                   for i,k in enumerate(('observations','actions','sampling_weights'))})
    rule.update(extra_imitation=dict(dataset=str(dataset),sha256=digest(dataset),batch_fraction=.4),
                bc_steps=6,bc_learning_rate=1.e-5)
    write_config(project/'config.yaml',c)
    model,norm=load_policy(project/'source',c)
    try:
        model.set_logger(configure(str(project/'warm_metrics'),[]))
        hot=copy.deepcopy(c)
        hot['training']['stability_guard'].update(bc_learning_rate=8e-5)
        guard=ActorUpdateGuard(model,hot,norm)
        with torch.no_grad():
            ref=guard.probabilities(model.policy)
        def loss(x,y):
            heads=model.policy.get_distribution(x).distribution
            return torch.stack([-h.log_prob(y[:,i]) for i,h in enumerate(heads)]).mean()
        def error():
            with torch.no_grad():
                heads=model.policy.get_distribution(guard.extra_x).distribution
                nll=torch.stack([-h.log_prob(guard.extra_labels[:,i]) for i,h in enumerate(heads)]).mean(0)
                return float((nll*guard.extra_weights).sum())
        history=[];initial=error()
        for block in range(40):
            before=guard.begin(model)
            for _ in range(6):
                idx=torch.multinomial(guard.extra_weights,192,replacement=True,generator=guard.generator)
                probe=torch.randint(len(guard.x),(192,),generator=guard.generator)
                heads=model.policy.get_distribution(guard.x[probe]).distribution
                keep=sum(torch.nn.functional.kl_div(h.logits,q[probe],reduction='batchmean')
                         for h,q in zip(heads,ref))
                stops=guard.x[guard.fixed_stops]
                stop_head=model.policy.get_distribution(stops).distribution[1]
                stop_cost=-stop_head.logits[:,guard.stop_index].mean()
                value=loss(guard.extra_x[idx],guard.extra_labels[idx])+6*keep+.3*stop_cost
                guard.optimizer.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(guard.parameters,.5)
                guard.optimizer.step()
            report=guard.finish(model,before,bc_loss=float(value.detach()))
            history.append(dict(block=block+1,nll=error(),**report))
        save_bundle(model,c,project/'warm',norm)
        write_json(project/'warm_report.json',dict(initial_training_nll=initial,final_training_nll=error(),
                    warm_supervised_steps=240,inherited_environment_steps=model.num_timesteps,history=history))
    finally:
        if norm:norm.close()
    return c


def pilot(project,c):
    manifests=json.loads((project/'validation_manifests.json').read_text())
    results={}
    for stage,name in [(2,'entry'),(0,'finish'),(1,'correction')]:
        cases=fixed_cases(manifests[str(stage)])
        if stage < 2:cases=balanced_cases(cases,36)
        result=assessment(project/'warm',c,cases,project,workers=4)
        write_json(project/f'warm_{name}.json',result)
        results[name]=sum(r['reason']=='success' and r['line_crossings']==0 for r in result['episodes'])
        if stage==2:
            par=[r for r in result['episodes'] if r['task_group']=='parallel']
            results.update(parallel=sum(r['reason']=='success' and r['line_crossings']==0 for r in par),
                           parallel_outside=sum(r['reason']=='out_of_bounds' for r in par))
        print(name,results,flush=True)
    origin=json.loads((project/'origin.json').read_text())
    base_round=int(Path(origin['source']).parent.name.split('_')[1])
    history=json.loads((Path(origin['project'])/'continuous/history.json').read_text())
    baseline=next(row for row in history if row['round']==base_round)
    prior=baseline['previous_skill_retention']
    base_counts={name:round(prior[str(i)]['clean_success_rate']*prior[str(i)]['attempts'])
                 for i,name in [(0,'finish'),(1,'correction')]}
    full=baseline['curriculum_validation']['episodes']
    base_counts.update(entry=sum(r['reason']=='success' and r['line_crossings']==0 for r in full),
                       parallel_outside=sum(r['task_group']=='parallel' and r['reason']=='out_of_bounds' for r in full))
    use_warm=(results['entry']>=base_counts['entry'] and results['finish']>=base_counts['finish']-1
              and results['correction']>=base_counts['correction']-1 and
              (results['parallel']>0 or results['parallel_outside']<base_counts['parallel_outside']))
    selected=project/('warm' if use_warm else 'source')
    write_json(project/'pilot_comparison.json',dict(baseline=base_counts,warm=results,selected=str(selected),
               curriculum='Boundary recovery starts and ongoing targeted imitation apply to either initialization'))
    initial=project/'fresh_pilot'
    initial.mkdir(exist_ok=True)
    (initial/'final').symlink_to(selected,target_is_directory=True)
    controller=project/'continuous';controller.mkdir(exist_ok=True)
    write_json(controller/'auto_status.json',dict(profile=2,resume=str(selected)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('project',type=Path);p.add_argument('archive',type=Path)
    a=p.parse_args();root=a.project.resolve()
    pilot(root,prepare(root,a.archive.resolve()))
