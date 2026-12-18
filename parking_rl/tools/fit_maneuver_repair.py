"""Fit verified training completions while retaining the frozen source policy.

Selection uses a separately generated development set, never validation maps.
The policy remains an unconstrained categorical PPO actor.
"""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from parking_rl.env import load_config
from parking_rl.learning import load_policy,save_bundle,write_json
from parking_rl.guarded_ppo import ActorUpdateGuard,actor_parameters,probability_kl


def main():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');p.add_argument('collections',nargs='+')
    p.add_argument('--updates',type=int,default=4000);p.add_argument('--lr',type=float,default=.0001)
    p.add_argument('--parallel',action='store_true')
    p.add_argument('--docking',action='store_true')
    p.add_argument('--retention-weight',type=float,default=1.5)
    p.add_argument('--anchor-label-weight',type=float,default=0.)
    p.add_argument('--moving-docking',action='store_true')
    p.add_argument('--speed-weight',type=float,default=.5)
    p.add_argument('--steering-weight',type=float,default=.5)
    a=p.parse_args();root=Path(a.output);root.mkdir(parents=True,exist_ok=False)
    c=load_config(Path(a.source)/'config.yaml');m,n=load_policy(a.source,c);torch.manual_seed(251125)
    if a.parallel:
        from parking_rl.parallel_residual_policy import install,isolate
        ref_model,ref_norm=load_policy(a.source,c)
        install(m,c,n,docking=a.docking);isolate(m,ref_model);ref_norm.close()
        # Policy class and full constructor live in SB3's checkpoint; YAML
        # stores only the serializable extra specification.
        c['training']['policy_kwargs']=dict(c['training'].get('policy_kwargs',{}),parallel_spec=m.policy.parallel_spec)
    guard=ActorUpdateGuard(m,c,n)
    params=[v for name,v in actor_parameters(m.policy) if not a.parallel or name.startswith('parallel_')]
    original={k:v.detach().clone() for k,v in m.policy.state_dict().items()}
    datasets={}
    speeds=torch.tensor(c['simulation']['action_encoding']['speed'])
    for split in ['train','dev']:
        xs=[];ys=[];weights=[];ids=[]
        for collection in a.collections:
            collection=Path(collection);reports={r['seed']:r for r in json.loads((collection/'report.json').read_text())}
            with np.load(collection/(split+'.npz')) as z:
                x=z['observations'];y=z['actions'];ep=z['episode_ids']
            w=np.zeros(len(x))
            for identifier in np.unique(ep):
                mask=ep==identifier;r=reports[int(identifier)]
                # Final braking and complete manoeuvres both matter. A long
                # trajectory does not drown out a short successful correction.
                weight=2. if r['mode']=='archive' else 1.
                if a.moving_docking:
                    weight={'archive':2.,'stop':.3,'docking':2.,'on_policy_docking':4.,'on_policy_planned_docking':4.,'lateral':3.}.get(r['mode'],1.)
                w[mask]=weight/sum(mask)
            xs.append(x);ys.append(y);weights.append(w);ids.append(ep)
        raw=np.concatenate(xs);labels=np.concatenate(ys);w=np.concatenate(weights);w/=w.sum()
        all_ids=np.concatenate(ids)
        if a.parallel:
            with torch.no_grad():
                mask=m.policy.parallel_mask(torch.tensor(n.normalize_obs(raw.copy()),dtype=torch.float32)).squeeze(-1).numpy()
            raw,labels,w,all_ids=raw[mask],labels[mask],w[mask],all_ids[mask];w/=w.sum()
        datasets[split]=(torch.tensor(n.normalize_obs(raw.copy()),dtype=torch.float32),torch.tensor(labels,dtype=torch.long),torch.tensor(w,dtype=torch.float32))
        if split=='train':
            np.savez_compressed(root/'training.npz',observations=raw,actions=labels,sampling_weights=w,episode_ids=all_ids)
    # Include the full existing movement examples in the retention probes.
    with np.load(c['training']['stability_guard']['extra_imitation']['dataset']) as z:
        old=torch.tensor(n.normalize_obs(z['observations'].copy()),dtype=torch.float32)
    retain=torch.cat([guard.x,old])
    with torch.no_grad():ref=[h.probs.clone() for h in m.policy.get_distribution(retain).distribution]
    stopids=torch.where(guard.fixed_stops)[0]
    optimizer=torch.optim.Adam(params,lr=a.lr)
    def nll(x,y):
        h=m.policy.get_distribution(x).distribution
        err=-a.steering_weight*h[0].log_prob(y[:,0])-a.speed_weight*h[1].log_prob(y[:,1])
        same=torch.sign(speeds)[None,:]==torch.sign(speeds[y[:,1]])[:,None]
        return err-2.*(h[1].probs*same).sum(1).clamp_min(1e-8).log()
    def metrics():
        with torch.no_grad():
            x,y,w=datasets['dev'];loss=float((nll(x,y)*w).sum())
            flips=int(((guard.probabilities(m.policy)[1].argmax(1)!=guard.stop_index)&guard.fixed_stops).sum())
        return dict(dev_loss=loss,stop_flips=flips)
    before=metrics();history=[];best=float('inf');best_step=0
    x,y,w=datasets['train']
    for step in range(1,a.updates+1):
        idx=torch.multinomial(w,256,replacement=True)
        ri=torch.randint(len(retain),(192,));si=stopids[torch.randint(len(stopids),(96,))]
        loss=nll(x[idx],y[idx]).mean()
        heads=m.policy.get_distribution(retain[ri]).distribution
        kl=probability_kl([r[ri] for r in ref],[h.probs for h in heads])
        stop=m.policy.get_distribution(guard.x[si]).distribution[1]
        stoploss=-stop.log_prob(torch.full((len(si),),guard.stop_index)).mean()
        loss=loss+a.retention_weight*kl+2.*stoploss
        if a.anchor_label_weight:
            ai=torch.multinomial(guard.weights,96,replacement=True)
            loss+=a.anchor_label_weight*nll(guard.x[ai],guard.labels[ai]).mean()
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params,.5);optimizer.step()
        if step%250==0:
            row=dict(step=step,**metrics(),train_loss=float(loss.detach()),retention_kl=float(kl.detach()))
            history.append(row);print(row,flush=True)
            if row['stop_flips']==0 and row['dev_loss']<best:
                best=row['dev_loss'];best_step=step
                # These weights were fitted by a separate Adam optimizer.
                # Old PPO moments describe the pre-fit actor, not this one.
                # Preserve the untouched critic/base optimizer histories.
                for parameter in params:m.policy.optimizer.state.pop(parameter,None)
                save_bundle(m,c,root/'selected',n)
            write_json(root/'report.json',dict(source=str(Path(a.source).resolve()),before=before,history=history,
                selected_step=best_step,selection='held_out_training_map_development_loss',validation_labels_used=False,
                training_settings=vars(a)))
    unchanged=[k for k in original if k.startswith(('mlp_extractor.value_net.','value_net.'))]
    assert all(torch.equal(original[k],m.policy.state_dict()[k]) for k in unchanged)
    if not best_step:raise RuntimeError('No candidate retained the stop probes')
    n.close()


if __name__=='__main__':main()
