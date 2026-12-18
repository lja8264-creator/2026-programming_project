"""Append mapped entrance observations while preserving existing PPO outputs.

The old actor and critic input matrices gain zero columns; all other weights
and optimizer moments are preserved. Training data uses only training maps.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from parking_rl.env import load_config,ParkingEnv
from parking_rl.learning import load_policy,save_bundle,write_json
from parking_rl.multimap_env import MultiMapParkingEnv
from parking_rl.providers import target_entrance


def expand_bundle(source,config,destination,probes):
    oldc=load_config(Path(source)/'config.yaml');old,on=load_policy(source,oldc)
    assert old.observation_space.shape==(68,)
    base=DummyVecEnv([lambda:ParkingEnv(config)])
    norm=VecNormalize(base,norm_obs=True,norm_reward=False);norm.training=False
    norm.obs_rms.mean=np.r_[on.obs_rms.mean,0.,0.]
    norm.obs_rms.var=np.r_[on.obs_rms.var,1.,1.]
    norm.obs_rms.count=on.obs_rms.count;norm.ret_rms=copy.deepcopy(on.ret_rms)
    norm.clip_obs=on.clip_obs;norm.epsilon=on.epsilon
    new=PPO('MlpPolicy',norm,n_steps=old.n_steps,batch_size=old.batch_size,n_epochs=old.n_epochs,
        learning_rate=old.learning_rate,gamma=old.gamma,gae_lambda=old.gae_lambda,ent_coef=old.ent_coef,
        target_kl=old.target_kl,policy_kwargs=old.policy_kwargs,device='cpu')
    state=new.policy.state_dict()
    for name,value in old.policy.state_dict().items():
        if value.shape==state[name].shape:state[name]=value.clone()
        else:
            assert value.ndim==2 and value.shape[1]==68 and state[name].shape==(value.shape[0],70)
            state[name]=torch.nn.functional.pad(value,(0,2))
    new.policy.load_state_dict(state)
    previous=dict(old.policy.named_parameters())
    for name,param in new.policy.named_parameters():
        saved=copy.deepcopy(old.policy.optimizer.state.get(previous[name],{}))
        for k,v in list(saved.items()):
            if isinstance(v,torch.Tensor) and v.ndim==2 and v.shape!=param.shape:
                saved[k]=torch.nn.functional.pad(v,(0,2))
        if saved:new.policy.optimizer.state[param]=saved
    new.num_timesteps=old.num_timesteps;new._n_updates=old._n_updates
    new.policy.set_training_mode(False)
    x=torch.tensor(on.normalize_obs(probes[:,:68].copy()),dtype=torch.float32)
    nx=torch.tensor(norm.normalize_obs(probes.copy()),dtype=torch.float32)
    with torch.no_grad():
        before=old.policy.get_distribution(x).distribution;after=new.policy.get_distribution(nx).distribution
        delta=max(float((a.probs-b.probs).abs().max()) for a,b in zip(before,after))
        assert delta<1e-6
        assert torch.equal(old.policy._predict(x,deterministic=True),new.policy._predict(nx,deterministic=True))
        torch.testing.assert_close(old.policy.predict_values(x),new.policy.predict_values(nx),rtol=1e-5,atol=1e-5)
    save_bundle(new,config,destination,norm);on.close();norm.close()
    return dict(source=str(Path(source).resolve()),maximum_action_probability_difference=delta,
                deterministic_actions_identical=True,optimizer_moments_preserved=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');p.add_argument('collections',nargs='+')
    a=p.parse_args();root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=False)
    c=load_config(Path(a.source)/'config.yaml');e=MultiMapParkingEnv(c);table={}
    for key,item in e.entries.items():
        if item['split']!='train':continue
        spec=e._read_map(key)
        for bay in spec['layout']['bays']:
            if bay['id']not in spec['target_ids']:continue
            k=tuple(np.round([bay['width'],bay['depth']],4));v=target_entrance(bay)
            if k in table:np.testing.assert_allclose(v,table[k],atol=.02)
            table[k]=v
    e.close()
    def augment(x):
        keys=np.round(x[:,4:6]*[6.,10.],4)
        extra=np.asarray([table[tuple(key)]for key in keys],np.float32)
        return np.concatenate([x,extra],axis=1)
    def dataset(source,dest):
        with np.load(source)as z:items={k:z[k].copy()for k in z.files}
        assert items['observations'].shape[1]==68
        items['observations']=augment(items['observations'])
        np.savez_compressed(dest,**items)
        return items['observations']
    rule=c['training']['stability_guard'];old_reference=rule['reference']
    probes=dataset(rule['dataset'],root/'stability_probes.npz')
    rule.update(dataset=str(root/'stability_probes.npz'),sha256=hashlib.sha256((root/'stability_probes.npz').read_bytes()).hexdigest(),reference=str(root/'reference'))
    dataset(rule['extra_imitation']['dataset'],root/'existing_imitation.npz')
    rule['extra_imitation'].update(dataset=str(root/'existing_imitation.npz'),sha256=hashlib.sha256((root/'existing_imitation.npz').read_bytes()).hexdigest())
    c['observation']['target_entrance']=True
    results={name:expand_bundle(source,c,root/name,probes)for name,source in [('reference',old_reference),('initial',a.source)]}
    for path in a.collections:
        path=Path(path);dest=root/path.name;dest.mkdir()
        (dest/'report.json').write_bytes((path/'report.json').read_bytes())
        for split in ['train','dev']:
            if (path/(split+'.npz')).exists():dataset(path/(split+'.npz'),dest/(split+'.npz'))
    write_json(root/'migration.json',dict(bundles=results,training_map_only_metadata=True,new_features=['target_entrance_goal_x','target_entrance_goal_y']))


if __name__=='__main__':main()
