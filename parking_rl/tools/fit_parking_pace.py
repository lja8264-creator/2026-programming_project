"""Fit only speed logits, then export conservative candidate interpolations."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from parking_rl.env import load_config
from parking_rl.learning import TimedPPO,load_policy,save_bundle,fingerprint


def copy_speed_rows(model,weight,bias,start):
    with torch.no_grad():
        model.policy.action_net.weight[start:].copy_(weight)
        model.policy.action_net.bias[start:].copy_(bias)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--project',required=True)
    p.add_argument('--output',required=True);p.add_argument('--updates',type=int,default=1000)
    a=p.parse_args();root=Path(a.project);out=Path(a.output)
    if a.updates<100:raise ValueError('At least 100 speed fitting updates required')
    if out.exists():raise ValueError('Preserve pace candidates: use a new output')
    out.mkdir(parents=True);c=load_config(root/'config.yaml');model,norm=load_policy(a.source,c)
    model=TimedPPO.load(Path(a.source)/'model.zip',device='cpu');torch.set_num_threads(1);torch.manual_seed(20261115)
    model.policy.set_training_mode(False)
    saved=copy.deepcopy(model.policy.state_dict());start=len(c['simulation']['action_encoding']['steering'])
    old_weight=model.policy.action_net.weight[start:].detach().clone();old_bias=model.policy.action_net.bias[start:].detach().clone()
    head=torch.nn.Linear(old_weight.shape[1],old_weight.shape[0]);head.weight.data.copy_(old_weight);head.bias.data.copy_(old_bias)
    optimizer=torch.optim.Adam(head.parameters(),lr=2e-4);data={}
    try:
        description=json.loads((root/'combined_and_ordinary/dataset.json').read_text())
        if description['preprocessing']!=fingerprint(c):raise ValueError('Speed replay contract differs')
        for split in ['train','dev']:
            path=root/'combined_and_ordinary'/(split+'.npz')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=description['splits'][split]['sha256']:
                raise ValueError('Speed replay hash mismatch')
            with np.load(path)as d:
                raw=d['observations'];obs=torch.as_tensor(norm.normalize_obs(raw))
                with torch.no_grad():
                    latent=model.policy.mlp_extractor.forward_actor(model.policy.extract_features(obs))
                    old_logits=model.policy.action_net(latent)[:,start:]
                data[split]=(latent,torch.as_tensor(d['actions'][:,1]).long(),
                    torch.as_tensor(d['sampling_weights'],dtype=torch.float32),
                    torch.as_tensor(np.linalg.norm(raw[:,:2]*12.,axis=1)<1.5),old_logits)
        x,y,prob,near,old=data['train'];near_indices=torch.nonzero(near).flatten()
        best=float('inf');curve=[]
        for step in range(1,a.updates+1):
            ix=torch.multinomial(prob,256,replacement=True);ni=near_indices[torch.randint(len(near_indices),(128,))]
            ce=torch.nn.functional.cross_entropy(head(x[ix]),y[ix])
            kl=torch.distributions.kl_divergence(torch.distributions.Categorical(logits=old[ni]),
                                               torch.distributions.Categorical(logits=head(x[ni]))).mean()
            loss=ce+3.*kl;optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),.5);optimizer.step()
            if step%100==0:
                dx,dy,dp,dn,do=data['dev']
                with torch.no_grad():
                    errors=torch.nn.functional.cross_entropy(head(dx),dy,reduction='none')
                    retention=torch.distributions.kl_divergence(torch.distributions.Categorical(logits=do[dn]),
                        torch.distributions.Categorical(logits=head(dx[dn]))).mean()
                    score=float((errors*dp/dp.sum()).sum()+3.*retention)
                curve.append(dict(update=step,score=score,near_kl=float(retention)))
                if score<best:best=score;selected=step;weights=copy.deepcopy(head.state_dict())
        head.load_state_dict(weights)
        for fraction in [.15,.3,.6,1.]:
            copy_speed_rows(model,old_weight+fraction*(head.weight.detach()-old_weight),
                            old_bias+fraction*(head.bias.detach()-old_bias),start)
            # Backbones, steering and critic remain exactly as inherited.
            for key,value in saved.items():
                current=model.policy.state_dict()[key]
                if key=='action_net.weight':assert torch.equal(current[:start],value[:start])
                elif key=='action_net.bias':assert torch.equal(current[:start],value[:start])
                else:assert torch.equal(current,value)
            # Do not reapply old speed momentum to the fitted speed logits.
            for param in (model.policy.action_net.weight,model.policy.action_net.bias):
                state=model.policy.optimizer.state.get(param,{})
                for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
                    if key in state:state[key][start:].zero_()
            save_bundle(model,c,out/('pace_'+str(round(fraction*100)).zfill(3)),norm)
        (out/'fit.json').write_text(json.dumps(dict(source=str(Path(a.source).resolve()),updates=a.updates,
            selected_update=selected,changed_parameters='Speed logit rows only',steering_backbone_critic_unchanged=True,
            speed_optimizer_moments_reset=True,normalization_unchanged=True,environment_steps_added=0,
            actual_environment_timesteps=model.num_timesteps,curve=curve),indent=2)+'\n')
        print('saved speed-only candidates',selected,flush=True)
    finally:norm.close()


if __name__=='__main__':main()
