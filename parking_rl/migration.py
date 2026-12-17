"""Explicit v1(29) -> paint v2(45) warm start, with a new optimizer."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from .env import ParkingEnv,load_config
from .learning import TimedPPO,load_policy,save_bundle,write_json
from .providers import observation_contract


def upgrade_paint(source,config,output):
    source=Path(source);output=Path(output)
    if output.exists() and any(output.iterdir()):raise ValueError('Migration output must be new')
    old_config=load_config(source/'config.yaml');old_names=observation_contract(old_config)[1]
    new_names=observation_contract(config)[1]
    if len(old_names)!=29 or len(new_names)!=45 or new_names[:29]!=old_names:
        raise ValueError('Only an explicit append-only 29-to-45 upgrade is supported')
    if old_config['vehicle']!=config['vehicle']:raise ValueError('Vehicle/action scales must match during warm start')
    old,old_norm=load_policy(source,old_config)
    cfg=config['training'];torch.set_num_threads(cfg['threads'])
    if bool(old_norm)!=bool(cfg['vec_normalize']):raise ValueError('Normalization mode must match')
    base=DummyVecEnv([lambda:ParkingEnv(config)]);norm=None
    if old_norm is not None:
        norm=VecNormalize(base,norm_obs=True,norm_reward=False,gamma=cfg['gamma'])
        norm.obs_rms.mean[:29]=old_norm.obs_rms.mean.copy();norm.obs_rms.var[:29]=old_norm.obs_rms.var.copy()
        norm.obs_rms.count=old_norm.obs_rms.count
        norm.ret_rms=copy.deepcopy(old_norm.ret_rms)
        norm.clip_obs=old_norm.clip_obs;norm.epsilon=old_norm.epsilon
    try:
        new=TimedPPO('MlpPolicy',norm or base,device=cfg['device'],seed=cfg['seed'],
                     **{k:cfg[k] for k in ('learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef')},
                     policy_kwargs=dict(net_arch=cfg['net_arch']),verbose=0)
        incoming=old.policy.state_dict();outgoing=new.policy.state_dict();expanded=[]
        for key,value in incoming.items():
            if outgoing[key].shape==value.shape:outgoing[key]=value.clone()
            elif key in ('mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight') and value.shape[1]==29:
                if outgoing[key].shape!=(value.shape[0],45):raise ValueError('Network architecture changed')
                outgoing[key]=torch.zeros_like(outgoing[key]);outgoing[key][:,:29]=value;expanded.append(key)
            else:raise ValueError(f'Unsupported policy shape change: {key}')
        if len(expanded)!=2:raise ValueError('Expected both actor and critic input layers to expand')
        new.policy.load_state_dict(outgoing);new.num_timesteps=old.num_timesteps
        save_bundle(new,config,output,norm)
        report=dict(source=str(source.resolve()),destination=str(output.resolve()),old_inputs=29,new_inputs=45,
                    expanded_layers=expanded,new_channel_weights='zero',optimizer_reset=True,
                    old_normalization='first 29 coordinates copied',new_normalization='mean 0, variance 1 priors; shared count inherited',
                    old_decision_dt=old_config['simulation']['dt'],new_decision_dt=config['simulation']['dt'],
                    timesteps=new.num_timesteps)
        write_json(output/'migration.json',report);return report
    finally:
        if old_norm is not None:old_norm.close()
        (norm or base).close()


def upgrade_drivable(source,config,output):
    """Append known free-space boundary rays, preserving the old initial policy."""
    source=Path(source);output=Path(output)
    if output.exists():raise ValueError('Migration output must be new')
    previous=load_config(source/'config.yaml');old_names=observation_contract(previous)[1];names=observation_contract(config)[1]
    if len(old_names)!=45 or len(names)!=61 or names[:45]!=old_names:
        raise ValueError('Expected explicit append-only 45-to-61 drivable-ray expansion')
    if previous['vehicle']!=config['vehicle']:raise ValueError('Vehicle control contract differs')
    old,old_norm=load_policy(source,previous);cfg=config['training'];torch.set_num_threads(cfg['threads'])
    base=DummyVecEnv([lambda:ParkingEnv(config)]);norm=VecNormalize(base,norm_obs=True,norm_reward=False,gamma=cfg['gamma'])
    try:
        if old_norm is None:raise ValueError('Expected normalized source model')
        norm.obs_rms.mean[:45]=old_norm.obs_rms.mean;norm.obs_rms.var[:45]=old_norm.obs_rms.var
        norm.obs_rms.count=old_norm.obs_rms.count;norm.ret_rms=copy.deepcopy(old_norm.ret_rms)
        norm.clip_obs=old_norm.clip_obs;norm.epsilon=old_norm.epsilon;norm.training=False
        model=TimedPPO('MlpPolicy',norm,device=cfg['device'],seed=cfg['seed'],
            **{k:cfg[k] for k in ('learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef')},
            policy_kwargs=dict(net_arch=cfg['net_arch'],activation_fn=old.policy.activation_fn),verbose=0)
        state=model.policy.state_dict();expanded=[]
        for key,value in old.policy.state_dict().items():
            if state[key].shape==value.shape:state[key]=value.clone()
            elif key in ('mlp_extractor.policy_net.0.weight','mlp_extractor.value_net.0.weight') and state[key].shape==(value.shape[0],61):
                state[key]=torch.zeros_like(state[key]);state[key][:,:45]=value;expanded.append(key)
            else:raise ValueError(f'Unsupported architecture change: {key}')
        if len(expanded)!=2:raise ValueError('Expected actor and critic input expansion')
        model.policy.load_state_dict(state);model.num_timesteps=old.num_timesteps
        save_bundle(model,config,output,norm)
        report=dict(source=str(source.resolve()),old_inputs=45,new_inputs=61,new_weights='zero',
            old_stats='copied',new_stats='mean0 variance1 prior; updated only during training',
            optimizer_reset=True,timesteps=model.num_timesteps)
        write_json(output/'migration.json',report);return report
    finally:
        if old_norm is not None:old_norm.close()
        norm.close()
