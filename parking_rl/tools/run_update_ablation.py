"""Isolate continuation updates against the same preserved policy and seeds."""
import argparse
from pathlib import Path
import torch
from stable_baselines3.common.logger import configure
from parking_rl.env import load_config
from parking_rl.learning import load_policy,save_bundle,write_json,train,TrainingSession,fixed_cases
from parking_rl.fresh_multimap_training import write_config,assessment
from parking_rl.multimap_env import MultiMapParkingEnv
from parking_rl.guarded_ppo import ActorUpdateGuard,actor_parameters,probability_kl
from parking_rl.maneuver_monitor import metrics,decision


def main():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('config');p.add_argument('output')
    p.add_argument('--steps',type=int,default=32768);p.add_argument('--bc-only',action='store_true')
    p.add_argument('--bc-steps',type=int);p.add_argument('--lr',type=float);p.add_argument('--bc-lr',type=float)
    p.add_argument('--imitation-mode',choices=['demonstrations','terminal_stops'])
    p.add_argument('--reset-fitted-optimizer',action='store_true')
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=False)
    c=load_config(a.config);c['training'].update(stop_file=str(root/'STOP'),checkpoint_every=8192)
    if a.bc_steps is not None:c['training']['stability_guard']['bc_steps']=a.bc_steps
    if a.lr is not None:c['training']['learning_rate']=a.lr
    if a.bc_lr is not None:c['training']['stability_guard']['bc_learning_rate']=a.bc_lr
    if a.imitation_mode:c['training']['stability_guard']['imitation_mode']=a.imitation_mode
    write_config(root/'config.yaml',c)
    source=Path(a.source)
    if a.reset_fitted_optimizer:
        model,norm=load_policy(source,c)
        weights={k:v.detach().clone()for k,v in model.policy.state_dict().items()}
        names=[];retained=[]
        for name,parameter in model.policy.named_parameters():
            if name.startswith(('parallel_actor.','parallel_action_net.','parallel_head.')):
                if parameter in model.policy.optimizer.state:names.append(name)
                model.policy.optimizer.state.pop(parameter,None)
            elif parameter in model.policy.optimizer.state:retained.append(name)
        assert all(torch.equal(v,model.policy.state_dict()[k])for k,v in weights.items())
        source=root/'optimizer_repaired_source';save_bundle(model,c,source,norm)
        write_json(root/'optimizer_repair.json',dict(policy_weights_unchanged=True,
            reset_fitted_actor_states=names,retained_untouched_optimizer_states=retained))
        if norm:norm.close()
    if a.bc_only:
        model,norm=load_policy(source,c);model.set_logger(configure(str(root/'log'),['csv']))
        guard=ActorUpdateGuard(model,c,norm);before=guard.probabilities(model.policy)
        original={name:v.detach().clone() for name,v in actor_parameters(model.policy)}
        updates=a.steps//(c['training']['n_steps']*c['training']['num_envs'])
        for i in range(updates):
            snapshot=guard.begin(model);loss=guard.small_imitation(model);guard.finish(model,snapshot,bc_loss=loss)
        save_bundle(model,c,root/'final',norm)
        write_json(root/'update_audit.json',dict(environment_steps=0,imitation_updates=updates*guard.rule['bc_steps'],
            probe_kl_from_source=float(probability_kl(before,guard.probabilities(model.policy))),guard=guard.last,
            max_parameter_change={prefix:max(float((v-original[name]).abs().max())for name,v in actor_parameters(model.policy) if name.startswith(prefix))
                for prefix in ['mlp_extractor.policy_net.','action_net.','parallel_actor.','parallel_head.']}))
        if norm:norm.close()
        bundle=root/'final'
    else:
        session=TrainingSession()
        try:
            report=train(c,root/'training',a.steps,c['multimap_training']['entry_mix']['validation'],
                source,env_factory=MultiMapParkingEnv,session=session)
            write_json(root/'update_audit.json',report)
        finally:session.close()
        bundle=root/'training/final'
    rule=c['training']['maneuver_retention']
    result=assessment(bundle,c,fixed_cases(rule['manifest']),root,workers=a.workers)
    observed=metrics(result['episodes']);verdict=decision(observed,rule['reference_metrics'],rule)
    write_json(root/'evaluation.json',dict(metrics=observed,decision=verdict,evaluation=result))
    print(observed,verdict,flush=True)


if __name__=='__main__':main()
