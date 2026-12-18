"""Continue a qualified update ablation with earlier checks and rate backoff."""
import argparse
import json
from pathlib import Path
import shutil
from parking_rl.env import load_config
from parking_rl.learning import write_json,load_policy,save_bundle
from parking_rl.fresh_multimap_training import write_config,launch


def main():
    p=argparse.ArgumentParser();p.add_argument('experiment');p.add_argument('project')
    p.add_argument('--candidate');p.add_argument('--base-actor-rate',type=float);a=p.parse_args()
    experiment=Path(a.experiment).resolve();root=Path(a.project).resolve()
    result=json.loads((experiment/'evaluation.json').read_text());observed=result['metrics']
    c=load_config(experiment/'config.yaml');rule=c['training']['maneuver_retention'];baseline=rule['reference_metrics']
    assert result['decision']['retained'],'Do not activate a rejected experiment'
    assert observed['parallel_success']+observed['other_success']>=baseline['parallel_success']+baseline['other_success']
    assert observed['parallel_success']>=baseline['parallel_success'] and observed['other_success']>=baseline['other_success']-1
    assert observed['switches']<=baseline['switches']+5,'Require near-baseline or fewer gear changes'
    assert (observed['parallel_success']+observed['other_success']>baseline['parallel_success']+baseline['other_success']
            or observed['switches']<baseline['switches']*.95),'Require measured improvement, not only retention'
    assert observed['ready_failures']==0
    origin=json.loads((experiment.parent/'origin.json').read_text());old=Path(origin['controller']).parent
    assert json.loads((old/'continuous/auto_status.json').read_text())['phase']=='stopped'
    candidate=Path(a.candidate).resolve() if a.candidate else experiment/'training/final'
    root.mkdir(parents=True,exist_ok=False)
    if a.base_actor_rate is not None:
        import torch
        from parking_rl.parallel_residual_policy import configure_base_actor_rate
        model,norm=load_policy(candidate,c)
        before={k:v.detach().clone()for k,v in model.policy.state_dict().items()}
        configure_base_actor_rate(model,a.base_actor_rate)
        assert all(torch.equal(v,model.policy.state_dict()[k])for k,v in before.items())
        c['training']['policy_kwargs']=dict(c['training'].get('policy_kwargs',{}),parallel_spec=model.policy.parallel_spec)
        original=candidate;candidate=root/'launch_source';save_bundle(model,c,candidate,norm)
        if norm:norm.close()
        write_json(root/'actor_rate_configuration.json',dict(source=str(original),policy_weights_unchanged=True,
            base_actor_scale=a.base_actor_rate,base_actor_frozen=False,adaptive_actor_and_critics_scale=1.))
    rule.update(reference_bundle=str(candidate),reference_metrics=observed,every_rounds=8,maximum_switch_ratio=1.10,
        learning_rate_backoff=dict(after_rejections=2,factor=.5,minimum=3e-6))
    if c['training']['stability_guard']['bc_steps']==0:
        c['training']['stability_guard'].pop('extra_imitation',None)
    # Rollback selects weights, not a lower interaction count on the dashboard.
    previous=json.loads((old/'continuous/auto_status.json').read_text())
    old_steps=int(json.loads((Path(previous['resume'])/'metadata.json').read_text())['timesteps'])
    c['training']['resume_timestep_floor']=max(old_steps,int(json.loads((candidate/'metadata.json').read_text())['timesteps']))
    c['training']['seed']+=100037
    c['training']['stop_file']=str(root/'continuous/STOP')
    write_config(root/'config.yaml',c)
    for name in ('legacy_config.yaml','legacy_reference.json','validation_manifests.json'):shutil.copy2(old/name,root/name)
    write_json(root/'pilot_comparison.json',dict(source_experiment=str(experiment),selected=str(candidate),
        baseline=baseline,selected_metrics=observed,additional_environment_steps=json.loads((experiment/'update_audit.json').read_text())['environment_steps'],
        reason='Isolated update comparison passed; online moving demonstrations removed',
        action_restrictions_added=False,physics_and_success_rules_unchanged=True))
    controller=root/'continuous';controller.mkdir()
    write_json(controller/'auto_status.json',dict(phase='prepared',resume=str(candidate),profile=2,history=[],
        stage_best={},parallel_alignment_level=2,entry_mix_level=0))
    launch(root)


if __name__=='__main__':main()
