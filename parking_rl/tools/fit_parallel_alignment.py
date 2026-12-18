"""Warm-start the actor from verified training data; no environment steps/UDP."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from parking_rl.env import load_config
from parking_rl.learning import TimedPPO,load_policy,save_bundle,demonstration_weights


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--project',required=True)
    p.add_argument('--output',required=True);p.add_argument('--updates',type=int,default=1500)
    a=p.parse_args();project=Path(a.project);output=Path(a.output)
    if output.exists():raise ValueError('Preserve candidate models: use a new output')
    output.mkdir(parents=True);c=load_config(project/'config.yaml');torch.set_num_threads(1);torch.manual_seed(195113)
    model,norm=load_policy(a.source,c);model=TimedPPO.load(Path(a.source)/'model.zip',device='cpu')
    critic={k:v.clone()for k,v in model.policy.state_dict().items()if 'value_net'in k}
    stats=(norm.obs_rms.mean.copy(),norm.obs_rms.var.copy(),norm.obs_rms.count)
    arrays={}
    for split in ['train','dev']:
        with np.load(project/'alignment'/(split+'.npz'))as d:
            x=torch.as_tensor(norm.normalize_obs(d['observations']));y=torch.as_tensor(d['actions']).long()
            w=demonstration_weights(d['observations'],d['actions'],c);w=torch.as_tensor(w/w.mean())
            arrays[split]=(x,y,w)
    x,y,w=arrays['train'];actor=list(model.policy.mlp_extractor.policy_net.parameters())+list(model.policy.action_net.parameters())
    lrs=[g['lr']for g in model.policy.optimizer.param_groups]
    for g in model.policy.optimizer.param_groups:g['lr']=3e-4
    def errors(x,y):
        heads=model.policy.get_distribution(x).distribution
        return torch.stack([-h.log_prob(y[:,i])for i,h in enumerate(heads)],1)
    best=float('inf');curve=[]
    try:
        for step in range(1,a.updates+1):
            ix=torch.randint(len(x),(128,));loss=((errors(x[ix],y[ix])*torch.tensor([1.,2.])).mean(1)*w[ix]).mean()
            model.policy.optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(actor,.5);model.policy.optimizer.step()
            if step%100==0 or step==1:
                with torch.no_grad():dx,dy,dw=arrays['dev'];score=float(errors(dx,dy).mean())
                row={'update':step,'train_loss':float(loss.detach()),'dev_nll':score};curve.append(row)
                if score<best:
                    best=score;state=copy.deepcopy(model.policy.state_dict());optim=copy.deepcopy(model.policy.optimizer.state_dict());best_step=step
                print(json.dumps(row),flush=True)
        model.policy.load_state_dict(state);model.policy.optimizer.load_state_dict(optim)
        for g,lr in zip(model.policy.optimizer.param_groups,lrs):g['lr']=lr
        assert all(torch.equal(model.policy.state_dict()[k],v)for k,v in critic.items())
        assert all(np.array_equal(before,after)for before,after in zip(stats,(norm.obs_rms.mean,norm.obs_rms.var,norm.obs_rms.count)))
        save_bundle(model,c,output/'model',norm)
        report=dict(source=str(Path(a.source).resolve()),source_sha256=hashlib.sha256((Path(a.source)/'model.zip').read_bytes()).hexdigest(),
            selected_update=best_step,updates=a.updates,dev_nll=best,curve=curve,
            environment_steps_added=0,timesteps=model.num_timesteps,normalization_unchanged=True,critic_unchanged=True,
            scope='Partial final-alignment curriculum; actual rollout success must be checked separately')
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    finally:norm.close()


if __name__=='__main__':main()
