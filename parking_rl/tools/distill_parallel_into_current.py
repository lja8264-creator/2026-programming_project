"""Fine-tune a copy, retaining current weights/normalization and rear behavior."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from parking_rl.env import load_config
from parking_rl.learning import TimedPPO, load_policy, save_bundle, fingerprint, demonstration_weights


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--dataset',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--updates',type=int,default=2000)
    args=p.parse_args()
    if args.output.exists():raise ValueError('Use a new candidate output.')
    args.output.mkdir(parents=True)
    c=load_config(args.dataset/'config.yaml');source_config=load_config(args.source/'config.yaml')
    if fingerprint(c)!=fingerprint(source_config):raise ValueError('Student observation/action contract changed')
    torch.set_num_threads(1);torch.manual_seed(193113)
    model,norm=load_policy(args.source,c)
    model=TimedPPO.load(args.source/'model.zip',device='cpu');model.policy.set_training_mode(True)
    reference=copy.deepcopy(model.policy);reference.set_training_mode(False)
    for parameter in reference.parameters():parameter.requires_grad_(False)
    norm_before=(norm.obs_rms.mean.copy(),norm.obs_rms.var.copy(),norm.obs_rms.count)
    value_before={k:v.clone()for k,v in model.policy.state_dict().items()if 'value_net' in k}
    arrays={}
    for split in ['train','dev']:
        with np.load(args.dataset/(split+'.npz'))as d:
            raw=d['observations'];arrays[split]=(torch.as_tensor(norm.normalize_obs(raw)),torch.as_tensor(d['actions']).long(),
                torch.as_tensor(d['is_transferred']),torch.as_tensor(demonstration_weights(raw,d['actions'],c)))
    x,y,mask,event_weights=arrays['train'];old=torch.nonzero(~mask).flatten();new=torch.nonzero(mask).flatten()
    event_weights=event_weights/event_weights[mask].mean()
    actor=list(model.policy.mlp_extractor.policy_net.parameters())+list(model.policy.action_net.parameters())
    original_lrs=[group['lr']for group in model.policy.optimizer.param_groups]
    for group in model.policy.optimizer.param_groups:group['lr']=2e-4
    def loss_at(policy,obs,actions):
        distributions=policy.get_distribution(obs).distribution
        return torch.stack([F.cross_entropy(d.logits,actions[:,i],reduction='none')for i,d in enumerate(distributions)],1)
    def kl_at(obs):
        with torch.no_grad():source=reference.get_distribution(obs).distribution
        target=model.policy.get_distribution(obs).distribution
        return sum(torch.distributions.kl_divergence(a,b).mean()for a,b in zip(source,target))
    best=float('inf');best_state=None;curve=[]
    try:
        for step in range(1,args.updates+1):
            ni=new[torch.randint(len(new),(128,))];oi=old[torch.randint(len(old),(128,))]
            nll=loss_at(model.policy,x[ni],y[ni]);nll=(nll*torch.tensor([1.,2.])).mean(1)
            imitation=(nll*event_weights[ni]).mean();retention=kl_at(x[oi])
            loss=imitation+4.*retention
            model.policy.optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(actor,.5);model.policy.optimizer.step()
            if step%100==0 or step==1:
                with torch.no_grad():
                    dx,dy,dm,dw=arrays['dev'];dev=loss_at(model.policy,dx[dm],dy[dm]).mean();old_kl=kl_at(dx[~dm]);score=float(dev+4*old_kl)
                row={'update':step,'train_imitation_loss':float(imitation),'retention_kl':float(retention),
                     'dev_command_nll':float(dev),'dev_retention_kl':float(old_kl),'dev_score':score}
                curve.append(row);print(json.dumps(row),flush=True)
                if score<best:
                    best=score;best_state=copy.deepcopy(model.policy.state_dict());best_step=step
                    best_optimizer=copy.deepcopy(model.policy.optimizer.state_dict())
                (args.output/'progress.json').write_text(json.dumps(curve,indent=2)+'\n')
        model.policy.load_state_dict(best_state)
        model.policy.optimizer.load_state_dict(best_optimizer)
        for group,lr in zip(model.policy.optimizer.param_groups,original_lrs):group['lr']=lr
        assert all(torch.equal(model.policy.state_dict()[k],v)for k,v in value_before.items())
        assert np.array_equal(norm_before[0],norm.obs_rms.mean)and np.array_equal(norm_before[1],norm.obs_rms.var)and norm_before[2]==norm.obs_rms.count
        save_bundle(model,c,args.output/'model',norm)
        report={'source':str(args.source.resolve()),'source_model_sha256':hashlib.sha256((args.source/'model.zip').read_bytes()).hexdigest(),
                'dataset':str(args.dataset.resolve()),'initial_weights_reinitialized':False,'normalization_unchanged':True,'critic_unchanged':True,
                'supervised_updates':args.updates,'selected_update':best_step,'selected_dev_score':best,'timesteps':model.num_timesteps,
                'environment_steps_added':0,'validation_labels_used':False,'held_out_used':False,'curve':curve}
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    finally:norm.close()


if __name__=='__main__':main()
