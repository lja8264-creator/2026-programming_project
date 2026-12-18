"""Finite offline regression investigation; never changes the active learner.

All models, cases and initial settings are frozen in a new output directory.
Training variants use training starts only. Evaluation cases are never fitted.
"""
import argparse
import copy
import csv
import json
import math
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch
import yaml
from stable_baselines3.common.logger import configure
from parking_rl.env import load_config
from parking_rl.generalization_env import GeneralizationParkingEnv
from parking_rl.learning import train, load_policy, save_bundle, write_json, fixed_cases
from parking_rl.parallel_evaluation import evaluate_bundle
from parking_rl.task_rehearsal import TaskRehearsal


class WithoutAlignmentBonus(GeneralizationParkingEnv):
    def step(self, action):
        observation,reward,terminated,truncated,info=super().step(action)
        bonus=info['reward_terms'].get('alignment_correction',0.)
        info['reward_terms']['alignment_correction']=0.
        return observation,reward-bonus,terminated,truncated,info


def status(root, phase, **values):
    write_json(root/'status.tmp',dict(phase=phase,pid=os.getpid(),updated_at_epoch=time.time(),**values))
    (root/'status.tmp').replace(root/'status.json')
    print(json.dumps(dict(phase=phase,**values),ensure_ascii=False),flush=True)


def trace(bundle, config, case, path):
    model,norm=load_policy(bundle,config);env=GeneralizationParkingEnv(config)
    rows=[]
    try:
        obs,info=env.reset(seed=case['seed'],options=case['options']|{'stage':case['stage']})
        for index in range(math.ceil(config['simulation']['horizon']/config['simulation']['dt'])+2):
            normalized=norm.normalize_obs(obs.copy()) if norm else obs
            with torch.no_grad():
                heads=model.policy.get_distribution(torch.as_tensor(normalized).unsqueeze(0)).distribution
                probabilities=[h.probs.detach().cpu().numpy()[0].tolist() for h in heads]
            action,_=model.predict(normalized,deterministic=True)
            obs,reward,term,trunc,info=env.step(action)
            rows.append(dict(index=index,action=action.tolist(),probabilities=probabilities,
                time=info['elapsed'],state=info['state'],goal=info['goal'],
                position_error=info['position_error'],angle_error=info['angle_error'],
                reason=info['reason'],gear_switches=info['gear_switches'],
                reward=reward,terms=info['reward_terms'],
                center_error_m=info.get('center_error_m'),
                left_clearance_m=info.get('left_clearance_m'),right_clearance_m=info.get('right_clearance_m')))
            if term or trunc:break
        result=dict(bundle=str(bundle),case=case,reason=info['reason'],rows=rows)
        write_json(path,result)
        return result
    finally:
        env.close()
        if norm:norm.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--round',type=int,default=130);parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args();root=Path(args.output).resolve();root.mkdir(exist_ok=False,parents=True)
    try:
        controller=Path(args.controller).resolve();base=load_config(controller/'launch_config.yaml')
        config=load_config(controller/'round_001/initial/config.yaml')
        source=controller/'round_001/initial';current=controller/f'round_{args.round:03d}/final'
        cases=fixed_cases(base['auto_training']['profiles'][0]['validation'])
        baseline=base['auto_training']['resume_best']['0']['validation']
        observed=json.loads((controller/f'round_{args.round:03d}/auto_validation.json').read_text())
        write_json(root/'frozen_inputs.json',dict(controller=str(controller),round=args.round,
            baseline_source=str(source),current_source=str(current),cases=cases,
            baseline=baseline,observed=observed,production_learner_changed=False))
        (root/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
        # Capture examples of lost successful parking, including final docking.
        names=['ordinary_validation_063','ordinary_validation_028',
               'parallel_finish_validation_058','parallel_finish_validation_066']
        chosen=[case for case in cases if case['name']in names]
        status(root,'paired_traces',cases=names)
        traces=[]
        for case in chosen:
            for label,bundle in [('baseline',source),('trained',current)]:
                t=trace(bundle,config,case,root/'traces'/f"{case['name']}_{label}.json")
                traces.append(dict(case=case['name'],model=label,reason=t['reason'],steps=len(t['rows'])))
        write_json(root/'trace_summary.json',traces)
        # Identical initial weights, normalization, PPO settings and training RNG.
        # Only the requested component is removed in each experiment.
        models={'baseline':source,'combined':controller/'round_001/final'}
        manifest=base['auto_training']['profiles'][0]['validation']
        original_stop=config['training'].get('stop_file')
        status(root,'bc_only',updates_per_task=16)
        model,norm=load_policy(source,config)
        try:
            model.set_logger(configure(str(root/'bc_optimizer'),[]))
            rehearsal=TaskRehearsal(config,norm,model.policy,model.num_timesteps)
            for _ in range(2):rehearsal.apply(model)
            models['bc_only']=root/'bc_only'
            save_bundle(model,config,models['bc_only'],norm)
            write_json(root/'bc_only_updates.json',rehearsal.statistics)
        finally:
            if norm:norm.close()
        variant=copy.deepcopy(config);variant['training'].pop('task_rehearsal',None)
        variant['training']['stop_file']=str(root/'STOP')
        status(root,'training_ppo_only',steps=4096)
        report=train(variant,root/'ppo_only_run',4096,manifest,source,env_factory=GeneralizationParkingEnv)
        models['ppo_only']=root/'ppo_only_run/final'
        status(root,'training_without_alignment_bonus',steps=4096)
        variant=copy.deepcopy(config);variant['training']['stop_file']=str(root/'STOP')
        report=train(variant,root/'without_bonus_run',4096,manifest,source,env_factory=WithoutAlignmentBonus)
        models['without_bonus']=root/'without_bonus_run/final'
        prior_project=Path('rear_parking/reports/steering_exploration_20261118_project.txt').read_text().strip()
        preflight=json.loads((Path(prior_project)/'preflight.json').read_text())
        old_prior_source=Path(preflight['source'])
        status(root,'training_old_angle_prior',steps=4096)
        report=train(variant,root/'old_prior_run',4096,manifest,old_prior_source,env_factory=GeneralizationParkingEnv)
        models['old_prior']=root/'old_prior_run/final'
        write_json(root/'variants.json',{k:str(v)for k,v in models.items()})
        # The subset covers every task and target, and deliberately includes all
        # reference successes to expose forgetting. It is NOT an overall score.
        groups={}
        for case in cases:groups.setdefault(case.get('task_group'),[]).append(case)
        names={case['name']for rows in groups.values()for case in rows[::5]}
        names.update(e['case']for e in baseline['episodes']if e['reason']=='success')
        diagnostic=[case for case in cases if case['name']in names]
        write_json(root/'diagnostic_cases.json',dict(split='validation',cases=diagnostic,
            sampling='20 evenly spread cases per task plus every baseline success; not an overall-rate estimate'))
        results={}
        for label in ['baseline','combined','bc_only','ppo_only','without_bonus','old_prior']:
            status(root,'evaluating_component',model=label,cases=len(diagnostic))
            result=evaluate_bundle(models[label],config,diagnostic,workers=args.workers,
                progress_file=root/'evaluation_progress.json',stage_limit=3,deterministic=True,
                env_factory=GeneralizationParkingEnv)
            write_json(root/f'{label}_diagnostic.json',result);results[label]=result['aggregate']
            write_json(root/'diagnostic_comparison.json',results)
        status(root,'complete',results=results,production_learner_changed=False)
    except BaseException:
        (root/'error.txt').write_text(traceback.format_exc());status(root,'failed')
        raise


if __name__=='__main__':main()
