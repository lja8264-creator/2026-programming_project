"""Joint actor warm start with balanced verified replay and partial-skill retention."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from parking_rl.env import load_config
from parking_rl.learning import TimedPPO,load_policy,save_bundle,demonstration_weights


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--project',required=True)
    p.add_argument('--output',required=True);p.add_argument('--updates',type=int,default=3000)
    p.add_argument('--steering-weight',type=float,default=1.)
    p.add_argument('--speed-weight',type=float,default=2.)
    a=p.parse_args();root=Path(a.project);out=Path(a.output)
    if not all(np.isfinite(v)and v>0 for v in (a.steering_weight,a.speed_weight)):
        raise ValueError('Positive finite imitation action weights required')
    if out.exists():raise ValueError('Preserve candidates: use a new output')
    out.mkdir(parents=True);c=load_config(root/'config.yaml');data=root/'combined_and_ordinary'
    model,norm=load_policy(a.source,c);model=TimedPPO.load(Path(a.source)/'model.zip',device='cpu');torch.set_num_threads(1);torch.manual_seed(196113)
    reference=copy.deepcopy(model.policy);reference.set_training_mode(False)
    for v in reference.parameters():v.requires_grad_(False)
    critic={k:v.clone()for k,v in model.policy.state_dict().items()if 'value_net'in k}
    stats=(norm.obs_rms.mean.copy(),norm.obs_rms.var.copy(),norm.obs_rms.count)
    arrays={}
    for split in ['train','dev']:
        with np.load(data/(split+'.npz'))as d:
            raw=d['observations'];pool=d['pool_ids'];w=demonstration_weights(raw,d['actions'],c)
            for value in [0,1]:w[pool==value]/=w[pool==value].mean()
            arrays[split]=(torch.as_tensor(norm.normalize_obs(raw)),torch.as_tensor(d['actions']).long(),
                torch.as_tensor(pool),torch.as_tensor(d['scope_ids']),torch.as_tensor(w),torch.as_tensor(d['sampling_weights'],dtype=torch.float32))
    x,y,pool,scope,w,prob=arrays['train'];partial=torch.nonzero((pool==0)&~scope).flatten()
    params=list(model.policy.mlp_extractor.policy_net.parameters())+list(model.policy.action_net.parameters());lrs=[g['lr']for g in model.policy.optimizer.param_groups]
    for g in model.policy.optimizer.param_groups:g['lr']=2e-4
    def loss_at(xx,yy):
        heads=model.policy.get_distribution(xx).distribution
        return torch.stack([-h.log_prob(yy[:,i])for i,h in enumerate(heads)],1)
    def retention(xx):
        with torch.no_grad():old=reference.get_distribution(xx).distribution
        new=model.policy.get_distribution(xx).distribution
        return sum(torch.distributions.kl_divergence(a,b).mean()for a,b in zip(old,new))
    best=float('inf');curve=[]
    try:
        for step in range(1,a.updates+1):
            ix=torch.multinomial(prob,256,replacement=True);pi=partial[torch.randint(len(partial),(64,))]
            imitation=((loss_at(x[ix],y[ix])*torch.tensor([a.steering_weight,a.speed_weight])).mean(1)*w[ix]).mean()
            loss=imitation+2.*retention(x[pi]);model.policy.optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(params,.5);model.policy.optimizer.step()
            if step%200==0 or step==1:
                dx,dy,dp,ds,dw,pr=arrays['dev']
                with torch.no_grad():
                    errors=loss_at(dx,dy).mean(1);kl=retention(dx[(dp==0)&~ds]);ordinary=float(errors[dp==1].mean());parallel=float(errors[dp==0].mean());score=.5*(ordinary+parallel)+2*float(kl)
                row=dict(update=step,ordinary_dev_nll=ordinary,parallel_dev_nll=parallel,partial_kl=float(kl),score=score);curve.append(row)
                if score<best:
                    best=score;state=copy.deepcopy(model.policy.state_dict());optim=copy.deepcopy(model.policy.optimizer.state_dict());selected=step
                (out/'progress.json').write_text(json.dumps(curve,indent=2)+'\n');print(json.dumps(row),flush=True)
        model.policy.load_state_dict(state);model.policy.optimizer.load_state_dict(optim)
        for g,lr in zip(model.policy.optimizer.param_groups,lrs):g['lr']=lr
        assert all(torch.equal(model.policy.state_dict()[k],v)for k,v in critic.items())
        assert all(np.array_equal(before,after)for before,after in zip(stats,(norm.obs_rms.mean,norm.obs_rms.var,norm.obs_rms.count)))
        save_bundle(model,c,out/'model',norm)
        (out/'report.json').write_text(json.dumps(dict(source=str(Path(a.source).resolve()),selected_update=selected,updates=a.updates,
            environment_steps_added=0,timesteps=model.num_timesteps,normalization_unchanged=True,critic_unchanged=True,curve=curve,
            action_weights=[a.steering_weight,a.speed_weight],
            scope='Supervised warm start only; validate actual neural rollouts independently'),indent=2)+'\n')
    finally:norm.close()


if __name__=='__main__':main()
