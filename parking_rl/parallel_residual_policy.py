"""Optional parallel-only categorical correction; original actor/critic retained.

The legacy gate uses observed slot dimensions. New policies can use the mapped
entrance direction to distinguish equally sized side-entry and end-entry bays.
An optional docking region permits learned final braking for ordinary bays.
No bay ID, planner output or hidden simulator vehicle state is used.
"""
import copy
import numpy as np
import torch
from torch import nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.distributions import MultiCategoricalDistribution


class ParallelResidualPolicy(ActorCriticPolicy):
    def __init__(self, *args, parallel_spec, **kwargs):
        self.parallel_spec = copy.deepcopy(parallel_spec)
        if not kwargs.get('share_features_extractor', True):
            raise ValueError('Parallel correction requires the existing shared flatten extractor')
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        if not isinstance(self.action_dist, MultiCategoricalDistribution):
            raise ValueError('Parallel correction requires existing categorical commands')
        spec = self.parallel_spec
        mean = np.asarray(spec['dimension_mean'], np.float32)
        scale = np.asarray(spec['dimension_scale'], np.float32)
        threshold = float(spec['aspect_threshold'])
        if mean.shape != (2,) or scale.shape != (2,) or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0) or not np.isfinite(threshold) or threshold <= 0:
            raise ValueError('Invalid observed parallel gate')
        self.register_buffer('parallel_dimension_mean', torch.tensor(mean))
        self.register_buffer('parallel_dimension_scale', torch.tensor(scale))
        entrance=spec.get('entrance_gate')
        if entrance:
            if len(entrance['indices'])!=2 or any(not 0<=i<self.observation_space.shape[0] for i in entrance['indices']):
                raise ValueError('Invalid entrance observation indices')
            self.register_buffer('parallel_entrance_mean',torch.tensor(entrance['mean'],dtype=torch.float32))
            self.register_buffer('parallel_entrance_scale',torch.tensor(entrance['scale'],dtype=torch.float32))
        docking = spec.get('docking_gate')
        if docking:
            for name in ('mean','scale'):
                values=np.asarray(docking[name],np.float32)
                if values.shape!=(4,) or not np.isfinite(values).all() or (name=='scale' and np.any(values<=0)):
                    raise ValueError('Invalid docking observation scales')
                self.register_buffer('parallel_docking_'+name,torch.tensor(values))
            if not 0 < docking['distance_m'] <= 1 or not 0 < docking['angle_rad'] < .3:
                raise ValueError('Invalid docking gate region')
        app_scale = float(spec.get('approach_logit_scale', 1.))
        dock_res_scale = float(spec.get('docking_residual_scale', 1.))
        if not np.isfinite(app_scale) or not 0 < app_scale <= 1:
            raise ValueError('Invalid approach_logit_scale')
        if not np.isfinite(dock_res_scale) or not 0 <= dock_res_scale <= 1:
            raise ValueError('Invalid docking_residual_scale')
        self.parallel_head = nn.Sequential(nn.Linear(self.observation_space.shape[0], 128), nn.Tanh(),
                                          nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, int(sum(self.action_space.nvec))))
        nn.init.zeros_(self.parallel_head[-1].weight)
        nn.init.zeros_(self.parallel_head[-1].bias)
        if spec.get('separate_actor', False):
            if any(True for _ in self.features_extractor.parameters()):
                raise ValueError('Independent parallel branches require the existing parameter-free extractor')
            self.parallel_actor = copy.deepcopy(self.mlp_extractor.policy_net)
            self.parallel_action_net = copy.deepcopy(self.action_net)
            self.parallel_critic = copy.deepcopy(self.mlp_extractor.value_net)
            self.parallel_value_net = copy.deepcopy(self.value_net)
        unclipped = spec.get('unclipped_residual')
        if unclipped:
            obs_dim = int(self.observation_space.shape[0])
            act_dim = int(sum(self.action_space.nvec))
            u_mean = np.asarray(unclipped['mean'], np.float32)
            u_scale = np.asarray(unclipped['scale'], np.float32)
            legacy_clip = float(unclipped.get('legacy_clip', 10.))
            if (u_mean.shape != (obs_dim,) or u_scale.shape != (obs_dim,) or
                    not np.isfinite(u_mean).all() or not np.isfinite(u_scale).all() or
                    np.any(u_scale <= 0) or not np.isfinite(legacy_clip) or legacy_clip <= 0):
                raise ValueError('Invalid unclipped_residual specification')
            self.register_buffer('unclipped_obs_mean', torch.tensor(u_mean))
            self.register_buffer('unclipped_obs_scale', torch.tensor(u_scale))
            self._legacy_obs_clip = legacy_clip
            def _make_raw_head(out_dim):
                net = nn.Sequential(
                    nn.Linear(obs_dim, 128), nn.LayerNorm(128), nn.SiLU(),
                    nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(),
                    nn.Linear(128, out_dim),
                )
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)
                return net
            def _make_raw_value():
                net = nn.Sequential(
                    nn.Linear(obs_dim, 128), nn.LayerNorm(128), nn.SiLU(),
                    nn.Linear(128, 1),
                )
                nn.init.zeros_(net[-1].weight)
                nn.init.zeros_(net[-1].bias)
                return net
            self.rear_raw_head = _make_raw_head(act_dim)
            self.parallel_raw_head = _make_raw_head(act_dim)
            self.rear_raw_value = _make_raw_value()
            self.parallel_raw_value = _make_raw_value()
        else:
            self._legacy_obs_clip = None
        self.optimizer = self.make_optimizer(lr_schedule(1))

    def make_optimizer(self, rate):
        scale = float(self.parallel_spec.get('base_actor_lr_scale', 1.))
        par_scale = float(self.parallel_spec.get('parallel_actor_lr_scale', 1.))
        res_scale = float(self.parallel_spec.get('residual_lr_scale', 1.))
        par_res_raw = self.parallel_spec.get('parallel_residual_lr_scale')
        par_res_scale = res_scale if par_res_raw is None else float(par_res_raw)
        crit_scale = float(self.parallel_spec.get('critic_lr_scale', 1.))
        if not np.isfinite(scale) or not 0 < scale <= 1:
            raise ValueError('Invalid base actor learning-rate scale')
        for name, val in (('parallel_actor_lr_scale', par_scale),
                          ('residual_lr_scale', res_scale),
                          ('parallel_residual_lr_scale', par_res_scale),
                          ('critic_lr_scale', crit_scale)):
            if not np.isfinite(val) or not 0 < val <= 1000:
                raise ValueError(f'Invalid {name}')
        multi = (par_scale != 1. or res_scale != 1. or par_res_raw is not None or crit_scale != 1.)
        if scale == 1. and not multi:
            return self.optimizer_class(self.parameters(), lr=rate, **self.optimizer_kwargs)
        if not self.parallel_spec.get('separate_actor', False):
            raise ValueError('Separate actors are required for different learning rates')
        if not multi:
            base = []; adaptive = []
            for name, p in self.named_parameters():
                (base if name.startswith(('mlp_extractor.policy_net.', 'action_net.')) else adaptive).append(p)
            return self.optimizer_class([
                dict(params=base, lr=rate * scale, parking_lr_scale=scale),
                dict(params=adaptive, lr=rate, parking_lr_scale=1.)], lr=rate, **self.optimizer_kwargs)
        base_actor, par_actor, res_actor, par_res_actor, critic = [], [], [], [], []
        for name, p in self.named_parameters():
            if name.startswith(('mlp_extractor.policy_net.', 'action_net.')):
                base_actor.append(p)
            elif name.startswith(('parallel_actor.', 'parallel_action_net.', 'parallel_head.')):
                par_actor.append(p)
            elif name.startswith('rear_raw_head.'):
                res_actor.append(p)
            elif name.startswith('parallel_raw_head.'):
                (res_actor if par_res_raw is None else par_res_actor).append(p)
            else:
                critic.append(p)
        groups = [
            dict(params=pts, lr=rate * sc, parking_lr_scale=sc)
            for pts, sc in ((base_actor, scale), (par_actor, par_scale),
                            (res_actor, res_scale), (par_res_actor, par_res_scale),
                            (critic, crit_scale))
            if pts
        ]
        return self.optimizer_class(groups, lr=rate, **self.optimizer_kwargs)

    def docking_mask(self, obs):
        docking = self.parallel_spec.get('docking_gate')
        if not docking:
            return torch.zeros((*obs.shape[:-1], 1), dtype=torch.bool, device=obs.device)
        dimensions = obs[..., 4:6] * self.parallel_dimension_scale + self.parallel_dimension_mean
        width, depth = dimensions[..., 0] * 6., dimensions[..., 1] * 10.
        valid = torch.isfinite(width) & torch.isfinite(depth) & (width > 0) & (depth > 0)
        pose = obs[..., :4] * self.parallel_docking_scale + self.parallel_docking_mean
        close = torch.linalg.vector_norm(pose[..., :2] * 12., dim=-1) <= docking['distance_m']
        aligned = torch.abs(torch.atan2(pose[..., 2], pose[..., 3])) <= docking['angle_rad']
        return (valid & close & aligned).unsqueeze(-1)

    def parallel_mask(self, obs):
        dimensions = obs[..., 4:6] * self.parallel_dimension_scale + self.parallel_dimension_mean
        width, depth = dimensions[..., 0] * 6., dimensions[..., 1] * 10.
        valid = torch.isfinite(width) & torch.isfinite(depth) & (width > 0) & (depth > 0)
        mask=valid & (depth >= self.parallel_spec['aspect_threshold'] * width)
        entrance=self.parallel_spec.get('entrance_gate')
        if entrance:
            direction=obs[...,entrance['indices']]*self.parallel_entrance_scale+self.parallel_entrance_mean
            mask=valid & (torch.abs(direction[...,1])>torch.abs(direction[...,0]))
        if self.parallel_spec.get('docking_gate'):
            mask = mask | self.docking_mask(obs).squeeze(-1)
        return mask.unsqueeze(-1)

    def _split_obs(self, obs):
        if self._legacy_obs_clip is None:
            return obs, None
        legacy = obs.clamp(-self._legacy_obs_clip, self._legacy_obs_clip)
        raw = (obs * self.unclipped_obs_scale + self.unclipped_obs_mean).clamp(-1., 1.)
        return legacy, raw

    def _parallel_distribution(self, obs, latent, raw=None):
        mask = self.parallel_mask(obs)
        app_scale = float(self.parallel_spec.get('approach_logit_scale', 1.))
        dock_res_scale = float(self.parallel_spec.get('docking_residual_scale', 1.))
        dock = self.docking_mask(obs) if (app_scale != 1. or dock_res_scale != 1.) else None
        logits = self.action_net(latent)
        if raw is not None:
            rear_res = self.rear_raw_head(raw)
            if dock_res_scale != 1.:
                rear_res = torch.where(dock, rear_res * dock_res_scale, rear_res)
            logits = logits + rear_res
        if self.parallel_spec.get('separate_actor', False):
            parallel = self.parallel_action_net(self.parallel_actor(self.extract_features(obs))) + self.parallel_head(obs)
            if raw is not None:
                par_res = self.parallel_raw_head(raw)
                if dock_res_scale != 1.:
                    par_res = torch.where(dock, par_res * dock_res_scale, par_res)
                parallel = parallel + par_res
            out = torch.where(mask, parallel, logits)
        else:
            correction = self.parallel_head(obs)
            if raw is not None:
                res_diff = self.parallel_raw_head(raw) - self.rear_raw_head(raw)
                if dock_res_scale != 1.:
                    res_diff = torch.where(dock, res_diff * dock_res_scale, res_diff)
                correction = correction + res_diff
            out = logits + correction * mask.to(logits.dtype)
        if app_scale != 1.:
            out = torch.where(dock, out, out * app_scale)
        return self.action_dist.proba_distribution(action_logits=out)

    def _parallel_values(self, obs, latent, raw=None):
        mask = self.parallel_mask(obs)
        values = self.value_net(latent)
        if raw is not None:
            values = values + self.rear_raw_value(raw)
        if self.parallel_spec.get('separate_actor', False):
            parallel = self.parallel_value_net(self.parallel_critic(self.extract_features(obs)))
            if raw is not None:
                parallel = parallel + self.parallel_raw_value(raw)
            values = torch.where(mask, parallel, values)
        return values

    def forward(self, obs, deterministic=False):
        legacy_obs, raw = self._split_obs(obs)
        latent_pi, latent_vf = self.mlp_extractor(self.extract_features(legacy_obs))
        distribution = self._parallel_distribution(legacy_obs, latent_pi, raw)
        actions = distribution.get_actions(deterministic=deterministic)
        return actions.reshape((-1, *self.action_space.shape)), self._parallel_values(legacy_obs, latent_vf, raw), distribution.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        legacy_obs, raw = self._split_obs(obs)
        latent_pi, latent_vf = self.mlp_extractor(self.extract_features(legacy_obs))
        distribution = self._parallel_distribution(legacy_obs, latent_pi, raw)
        return self._parallel_values(legacy_obs, latent_vf, raw), distribution.log_prob(actions), distribution.entropy()

    def get_distribution(self, obs):
        legacy_obs, raw = self._split_obs(obs)
        latent = self.mlp_extractor.forward_actor(self.extract_features(legacy_obs))
        return self._parallel_distribution(legacy_obs, latent, raw)

    def predict_values(self, obs):
        legacy_obs, raw = self._split_obs(obs)
        latent = self.mlp_extractor.forward_critic(self.extract_features(legacy_obs))
        return self._parallel_values(legacy_obs, latent, raw)

    def _get_constructor_parameters(self):
        return dict(super()._get_constructor_parameters(), parallel_spec=self.parallel_spec)


def specification(config, norm):
    """Fail rather than route any selected ordinary bay to the correction."""
    if norm is not None and not config['training'].get('freeze_obs_normalization', False):
        raise ValueError('Parallel dimension gate requires the existing frozen observation normalization')
    targets = set(config['direct_ppo']['target_ids'])
    bays = [b for b in config['layout']['bays'] if b['id'] in targets]
    parallel = [b['depth'] / b['width'] for b in bays if b.get('parking_style') == 'parallel']
    ordinary = [b['depth'] / b['width'] for b in bays if b.get('parking_style') != 'parallel']
    if not parallel or not ordinary or min(parallel) - max(ordinary) < .05:
        raise ValueError('Observed dimensions cannot separate selected parallel/ordinary targets')
    threshold = (min(parallel) + max(ordinary)) / 2
    mean = norm.obs_rms.mean[4:6] if norm is not None else np.zeros(2)
    scale = np.sqrt(norm.obs_rms.var[4:6] + norm.epsilon) if norm is not None else np.ones(2)
    return dict(aspect_threshold=float(threshold), dimension_mean=mean.tolist(), dimension_scale=scale.tolist(),
                observed_inputs=['width/6', 'depth/10'], selected_targets_only_validation=True)


def configure_policy_rates(model, spec):
    """Update per-branch learning rates and approach logit tempering losslessly."""
    policy = model.policy
    if not isinstance(policy, ParallelResidualPolicy) or not policy.parallel_spec.get('separate_actor'):
        raise ValueError('Expected a separate parking actor')
    keys = ('base_actor_lr_scale', 'parallel_actor_lr_scale', 'residual_lr_scale',
            'parallel_residual_lr_scale', 'critic_lr_scale', 'approach_logit_scale',
            'docking_residual_scale')
    updates = {k: float(spec[k]) for k in keys if spec.get(k) is not None}
    if not updates:
        return
    previous = copy.deepcopy(policy.parallel_spec)
    candidate = dict(previous, **updates)
    app_scale = float(candidate.get('approach_logit_scale', 1.))
    dock_res_scale = float(candidate.get('docking_residual_scale', 1.))
    if not np.isfinite(app_scale) or not 0 < app_scale <= 1:
        raise ValueError('Invalid approach_logit_scale')
    if not np.isfinite(dock_res_scale) or not 0 <= dock_res_scale <= 1:
        raise ValueError('Invalid docking_residual_scale')
    old = policy.optimizer
    rate = old.param_groups[-1]['lr'] / old.param_groups[-1].get('parking_lr_scale', 1.)
    policy.parallel_spec = candidate
    try:
        new = policy.make_optimizer(rate)
    except Exception:
        policy.parallel_spec = previous
        raise
    for p, state in old.state.items():
        new.state[p] = copy.deepcopy(state)
    for group in new.param_groups:
        group.update({k: copy.deepcopy(v) for k, v in old.param_groups[-1].items()
                      if k not in ('params', 'lr', 'parking_lr_scale')})
    policy.optimizer = new
    model.policy_kwargs = dict(model.policy_kwargs, parallel_spec=copy.deepcopy(policy.parallel_spec))


def configure_base_actor_rate(model, scale):
    """Change future approach learning speed, preserving policy and Adam state."""
    configure_policy_rates(model, dict(base_actor_lr_scale=float(scale)))


def install(model, config, norm, *, docking=False):
    """Keep inherited base parameters and optimizer moments; add a zero head."""
    if isinstance(model.policy, ParallelResidualPolicy):
        raise ValueError('Preserve the original reference; do not install a second correction')
    old = model.policy
    spec = specification(config, norm)
    if config.get('observation',{}).get('target_entrance',False):
        from .providers import observation_contract
        names=observation_contract(config)[1]
        indices=[names.index('target_entrance_goal_'+axis)for axis in ('x','y')]
        spec['entrance_gate']=dict(indices=indices,
            mean=norm.obs_rms.mean[indices].tolist() if norm is not None else [0.,0.],
            scale=np.sqrt(norm.obs_rms.var[indices]+norm.epsilon).tolist() if norm is not None else [1.,1.])
    if docking:
        spec['docking_gate']=dict(distance_m=.65,angle_rad=.12,
            mean=norm.obs_rms.mean[:4].tolist() if norm is not None else [0.]*4,
            scale=np.sqrt(norm.obs_rms.var[:4]+norm.epsilon).tolist() if norm is not None else [1.]*4)
    kwargs = old._get_constructor_parameters()
    kwargs.update(lr_schedule=model.lr_schedule, parallel_spec=spec)
    new = ParallelResidualPolicy(**kwargs).to(model.device)
    loaded = new.load_state_dict(old.state_dict(), strict=False)
    if loaded.unexpected_keys or any(not k.startswith('parallel_') for k in loaded.missing_keys):
        raise ValueError('Original policy architecture differs')
    previous = dict(old.named_parameters())
    for name, parameter in new.named_parameters():
        if name in previous and previous[name] in old.optimizer.state:
            new.optimizer.state[parameter] = copy.deepcopy(old.optimizer.state[previous[name]])
    for target, source in zip(new.optimizer.param_groups, old.optimizer.param_groups):
        target.update({k: copy.deepcopy(v) for k, v in source.items() if k != 'params'})
    new.set_training_mode(False)
    model.policy = new
    model.policy_class = ParallelResidualPolicy
    model.policy_kwargs = dict(model.policy_kwargs, parallel_spec=spec)
    return spec


def isolate(model, reference):
    """Keep learned parallel behavior exactly; restore original ordinary core.

    Separate actors and critics prevent future parallel gradients from changing
    ordinary parameters. Existing PPO settings and action/observation schemas
    are unchanged. Both input models must use the same frozen normalization.
    """
    learned = model.policy; original = reference.policy
    if not isinstance(learned, ParallelResidualPolicy):
        raise ValueError('Isolate a parallel candidate against its preserved original')
    if learned.observation_space != original.observation_space or learned.action_space != original.action_space:
        raise ValueError('Original and parallel contracts differ')
    spec = dict(learned.parallel_spec, separate_actor=True)
    kwargs = learned._get_constructor_parameters()
    kwargs.update(lr_schedule=model.lr_schedule, parallel_spec=spec)
    new = ParallelResidualPolicy(**kwargs).to(model.device)
    ordinary_state = {k: v for k, v in original.state_dict().items() if not k.startswith('parallel_')}
    loaded = new.load_state_dict(ordinary_state, strict=False)
    if loaded.unexpected_keys or any(not k.startswith('parallel_') for k in loaded.missing_keys):
        raise ValueError('Original base architecture differs')
    new.parallel_head.load_state_dict(learned.parallel_head.state_dict())
    if learned.parallel_spec.get('separate_actor', False):
        mapping = [(name, getattr(learned, name), name) for name in
            ('parallel_actor', 'parallel_action_net', 'parallel_critic', 'parallel_value_net')]
    else:
        mapping = [('parallel_actor', learned.mlp_extractor.policy_net, 'mlp_extractor.policy_net'),
                   ('parallel_action_net', learned.action_net, 'action_net'),
                   ('parallel_critic', learned.mlp_extractor.value_net, 'mlp_extractor.value_net'),
                   ('parallel_value_net', learned.value_net, 'value_net')]
    for name, source, _ in mapping: getattr(new, name).load_state_dict(source.state_dict())
    original_parameters = dict(original.named_parameters()); learned_parameters = dict(learned.named_parameters())
    for name, parameter in new.named_parameters():
        source_policy, source_name = original, name
        if name.startswith('parallel_head.'):
            source_policy = learned
        for prefix, _, source_prefix in mapping:
            if name.startswith(prefix + '.'):
                source_policy, source_name = learned, source_prefix + name[len(prefix):]
                break
        table = learned_parameters if source_policy is learned else original_parameters
        source_parameter = table.get(source_name)
        if source_parameter is not None and source_parameter in source_policy.optimizer.state:
            new.optimizer.state[parameter] = copy.deepcopy(source_policy.optimizer.state[source_parameter])
    for target, source in zip(new.optimizer.param_groups, original.optimizer.param_groups):
        target.update({k: copy.deepcopy(v) for k, v in source.items() if k != 'params'})
    new.set_training_mode(False)
    model.policy = new; model.policy_class = ParallelResidualPolicy
    model.policy_kwargs = dict(model.policy_kwargs, parallel_spec=spec)
    return spec


def install_unclipped_residual(model, norm, *, unclipped_clip_obs=25000.):
    """Add zero-init LayerNorm+SiLU raw-observation residual heads losslessly.

    Legacy branches keep exact [-10, 10] clamped normalized observations while
    new residual heads receive reconstructed [-1, 1] physical observations free
    of frozen Stage-0/1 VecNormalize clipping and Tanh saturation.
    """
    old = model.policy
    if not isinstance(old, ParallelResidualPolicy):
        raise ValueError('install_unclipped_residual requires ParallelResidualPolicy')
    if norm is not None:
        mean = norm.obs_rms.mean.astype(np.float32).tolist()
        scale = np.sqrt(norm.obs_rms.var + norm.epsilon).astype(np.float32).tolist()
        legacy_clip = float(old.parallel_spec.get('unclipped_residual', {}).get('legacy_clip', min(10., float(norm.clip_obs))))
        norm.clip_obs = float(unclipped_clip_obs)
    else:
        obs_dim = int(old.observation_space.shape[0])
        mean = [0.] * obs_dim
        scale = [1.] * obs_dim
        legacy_clip = 10.
    if old.parallel_spec.get('unclipped_residual'):
        return old.parallel_spec
    spec = copy.deepcopy(old.parallel_spec)
    spec['unclipped_residual'] = dict(mean=mean, scale=scale, legacy_clip=legacy_clip)
    kwargs = old._get_constructor_parameters()
    kwargs.update(lr_schedule=model.lr_schedule, parallel_spec=spec)
    new = ParallelResidualPolicy(**kwargs).to(model.device)
    new_prefixes = ('rear_raw_head.', 'parallel_raw_head.', 'rear_raw_value.', 'parallel_raw_value.', 'unclipped_obs_')
    loaded = new.load_state_dict(old.state_dict(), strict=False)
    if loaded.unexpected_keys or any(not k.startswith(new_prefixes) for k in loaded.missing_keys):
        raise ValueError(f'Unexpected architecture diff during unclipped upgrade: {loaded}')
    previous = dict(old.named_parameters())
    for name, parameter in new.named_parameters():
        if name in previous and previous[name] in old.optimizer.state:
            new.optimizer.state[parameter] = copy.deepcopy(old.optimizer.state[previous[name]])
    for target, source in zip(new.optimizer.param_groups, old.optimizer.param_groups):
        target.update({k: copy.deepcopy(v) for k, v in source.items() if k != 'params'})
    new.set_training_mode(old.training)
    model.policy = new
    model.policy_class = ParallelResidualPolicy
    model.policy_kwargs = dict(model.policy_kwargs, parallel_spec=spec)
    return spec
