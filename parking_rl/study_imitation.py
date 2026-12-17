"""Warm-start categorical BC, preserving observations, critic and action bins."""
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .learning import fingerprint,load_policy,save_bundle,write_json


def fit(config,source,dataset,output,epochs=30,seed=20261116):
    root=Path(output)
    if root.exists():raise ValueError('Preserve supervised runs: use a new output')
    root.mkdir(parents=True);dataset=Path(dataset);desc=json.loads((dataset/'dataset.json').read_text())
    if desc['preprocessing']!=fingerprint(config):raise ValueError('Expert observation/action contract differs')
    model,norm=load_policy(source,config);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    policy=model.policy;actor=list(policy.mlp_extractor.policy_net.parameters())+list(policy.action_net.parameters())
    optimizer=torch.optim.Adam(actor,lr=3e-4);data={};begin=time.perf_counter()
    try:
        for split in ('train','dev'):
            path=dataset/(split+'.npz')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=desc['splits'][split]['sha256']:
                raise ValueError('Expert dataset hash changed')
            with np.load(path) as z:
                raw=z['observations'];labels=z['actions'];weights=z['sampling_weights']
            if not np.isfinite(raw).all() or labels.shape!=(len(raw),2):raise ValueError('Invalid BC samples')
            from .action_codec import decode
            decode(config,labels)  # Reject out-of-range or noninteger labels.
            data[split]=(torch.as_tensor(norm.normalize_obs(raw.copy()) if norm else raw,device=model.device),
                torch.as_tensor(labels,dtype=torch.long,device=model.device),
                torch.as_tensor(weights/weights.mean(),dtype=torch.float32,device=model.device))
        def loss(split,indices=None):
            x,y,w=data[split]
            if indices is not None:x=x[indices];y=y[indices];w=w[indices]
            heads=policy.get_distribution(x).distribution
            return ((-heads[0].log_prob(y[:,0])-2*heads[1].log_prob(y[:,1]))/3*w).mean()
        with torch.no_grad():initial=float(loss('dev'))
        best=initial;state=copy.deepcopy(policy.state_dict());best_epoch=0;history=[]
        for epoch in range(1,epochs+1):
            policy.set_training_mode(True)
            for indices in np.array_split(rng.permutation(len(data['train'][0])),max(1,int(np.ceil(len(data['train'][0])/256)))):
                value=loss('train',indices);optimizer.zero_grad();value.backward()
                torch.nn.utils.clip_grad_norm_(actor,.5);optimizer.step()
            policy.set_training_mode(False)
            with torch.no_grad():train_loss=float(loss('train'));dev_loss=float(loss('dev'))
            history.append(dict(epoch=epoch,train_loss=train_loss,dev_loss=dev_loss))
            if dev_loss<best:best=dev_loss;state=copy.deepcopy(policy.state_dict());best_epoch=epoch
            if epoch-best_epoch>=8:break
        policy.load_state_dict(state);policy.set_training_mode(False)
        # PPO's actor moments refer to weights from before BC. Leave the critic
        # and its moments intact; explicitly discard only the changed actor's.
        for parameter in actor:policy.optimizer.state.pop(parameter,None)
        save_bundle(model,config,root/'model',norm)
        result=dict(source=str(source),dataset=str(dataset),initial_dev_loss=initial,best_dev_loss=best,
            best_epoch=best_epoch,history=history,wall_seconds=time.perf_counter()-begin,
            source_weights_warm_started=True,critic_unchanged=True,observation_normalization_frozen=True,
            inherited_environment_steps=model.num_timesteps,supervised_updates_not_environment_steps=True,
            actor_optimizer_moments_cleared=True,reference_controller_at_inference=False)
        write_json(root/'bc_report.json',result);return result
    finally:
        if norm:norm.close()
