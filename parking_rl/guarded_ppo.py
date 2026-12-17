"""Bound complete actor updates, including optional tiny imitation updates.

The PPO algorithm is SB3's implementation. This guard uses training-only probes
and a frozen reference to retain verified final-stop actions. Critic updates
are retained when an excessive actor step is damped or rejected.
"""
import contextlib
import copy
import hashlib
from pathlib import Path
import numpy as np
import torch
from .learning import TimedPPO


def actor_parameters(policy):
    prefixes=('mlp_extractor.policy_net.','action_net.','parallel_actor.',
              'parallel_action_net.','parallel_head.','rear_raw_head.','parallel_raw_head.')
    return [(n,p)for n,p in policy.named_parameters()if n.startswith(prefixes)]


@contextlib.contextmanager
def separate_actor_critic_grad_clip(policy, actor_max_norm):
    """Clip actor and critic gradients separately so large value losses cannot crush actor updates."""
    actor=[p for _,p in actor_parameters(policy)]
    actor_ids={id(p) for p in actor}
    critic=[p for p in policy.parameters() if id(p) not in actor_ids]
    all_ids=actor_ids | {id(p) for p in critic}
    original=torch.nn.utils.clip_grad_norm_
    def clipped(parameters, max_norm, *args, **kwargs):
        params=list(parameters)
        if len(params)==len(all_ids) and {id(p) for p in params}==all_ids:
            a_norm=original(actor, actor_max_norm, *args, **kwargs) if actor else torch.tensor(0.)
            c_norm=original(critic, max_norm, *args, **kwargs) if critic else torch.tensor(0.)
            return torch.sqrt(a_norm.square()+c_norm.square())
        return original(params, max_norm, *args, **kwargs)
    torch.nn.utils.clip_grad_norm_=clipped
    try:yield
    finally:torch.nn.utils.clip_grad_norm_=original


def probability_kl(old,new):
    return torch.stack([(p*(p.clamp_min(1e-9).log()-q.clamp_min(1e-9).log())).sum(-1).mean()
                        for p,q in zip(old,new)]).max()


class ActorUpdateGuard:
    def __init__(self,model,config,norm):
        from .learning import load_policy
        self.rule=copy.deepcopy(config['training']['stability_guard'])
        self.imitation_mode=self.rule.get('imitation_mode','demonstrations')
        if self.imitation_mode not in ('demonstrations','terminal_stops'):
            raise ValueError('Invalid online imitation mode')
        self.command_speeds=config['simulation']['action_encoding']['speed']
        direction_weight=float(self.rule.get('direction_loss_weight',0.))
        if not np.isfinite(direction_weight) or direction_weight<0:
            raise ValueError('Invalid direction imitation weight')
        path=Path(self.rule['dataset']);payload=path.read_bytes()
        if hashlib.sha256(payload).hexdigest()!=self.rule['sha256']:raise ValueError('Guard training dataset changed')
        with np.load(path)as data:
            raw=data['observations'].copy();self.labels=torch.as_tensor(data['actions'],dtype=torch.long,device=model.device)
            terminal=np.asarray(data['terminal_stop'],bool);weights=np.asarray(data['sampling_weights'],float)
        if len(raw)<32 or terminal.shape!=(len(raw),)or weights.shape!=(len(raw),)or not np.isfinite(raw).all()or np.any(weights<=0):
            raise ValueError('Invalid training-only stability probes')
        normalized=norm.normalize_obs(raw.copy())if norm else raw
        self.x=torch.as_tensor(normalized,dtype=torch.float32,device=model.device)
        self.weights=torch.as_tensor(weights/weights.sum(),dtype=torch.float32,device=model.device)
        self.named=actor_parameters(model.policy);self.parameters=[p for _,p in self.named]
        self.optimizer=torch.optim.Adam(self.parameters,lr=float(self.rule.get('bc_learning_rate',3e-6)))
        self.generator=torch.Generator(device=model.device);self.generator.manual_seed(int(config['training']['seed'])+48611)
        self.extra_size = 0
        extra = self.rule.get('extra_imitation')
        if extra:
            path = Path(extra['dataset'])
            if hashlib.sha256(path.read_bytes()).hexdigest() != extra['sha256']:
                raise ValueError('Extra imitation dataset changed')
            with np.load(path, allow_pickle=False) as data:
                x, labels, weights = (data[key] for key in ('observations', 'actions', 'sampling_weights'))
            batch = int(self.rule.get('batch_size', 256))
            fraction = float(extra['batch_fraction'])
            if not 0 < fraction < 1 or not 0 < round(batch*fraction) < batch:
                raise ValueError('Invalid extra imitation fraction')
            if (x.ndim != 2 or x.shape[1:] != raw.shape[1:] or not len(x) or not np.isfinite(x).all()
                    or labels.shape != (len(x), len(model.action_space.nvec)) or labels.dtype.kind not in 'iu'
                    or (labels < 0).any() or (labels >= model.action_space.nvec).any()
                    or weights.shape != (len(x),) or not np.isfinite(weights.sum()) or not (weights > 0).all()):
                raise ValueError('Invalid extra imitation examples')
            self.extra_size = round(batch * fraction)
            self.extra_x = torch.as_tensor(norm.normalize_obs(x) if norm else x, dtype=torch.float32, device=model.device)
            self.extra_labels = torch.as_tensor(labels, dtype=torch.long, device=model.device)
            self.extra_weights = torch.as_tensor(weights / weights.sum(), dtype=torch.float32, device=model.device)
            self.extra_generator = torch.Generator(device=model.device)
            self.extra_generator.manual_seed(int(config['training']['seed']) + 48612)
        self.stop_index=int(np.argmin(np.abs(config['simulation']['action_encoding']['speed'])))
        reference,reference_norm=load_policy(self.rule['reference'],config)
        try:
            if bool(reference_norm)!=bool(norm):raise ValueError('Guard reference normalization differs')
            if norm is not None:
                if not np.array_equal(norm.obs_rms.mean,reference_norm.obs_rms.mean)or not np.array_equal(norm.obs_rms.var,reference_norm.obs_rms.var):
                    raise ValueError('Guard requires the same frozen normalization')
            confidence=float(self.rule.get('reference_stop_min_probability',0.))
            if not 0.<=confidence<=1.:raise ValueError('Invalid reference stop confidence')
            with torch.no_grad():
                ref_probs=reference.policy.get_distribution(self.x).distribution[1].probs
            self.fixed_stops=(torch.as_tensor(terminal,device=model.device)&(ref_probs.argmax(1)==self.stop_index)
                &(ref_probs[:,self.stop_index]>=confidence))
        finally:
            if reference_norm:reference_norm.close()
        if int(self.fixed_stops.sum())<16:raise ValueError('Insufficient verified final-stop reference probes')
        self.last={};self.updates=0

    def probabilities(self,policy):
        with torch.no_grad():return[h.probs.detach().clone()for h in policy.get_distribution(self.x).distribution]

    def begin(self,model):
        policy=model.policy
        return dict(values={n:p.detach().clone()for n,p in self.named},
            optimizer={n:copy.deepcopy(policy.optimizer.state.get(p))for n,p in self.named},
            bc_optimizer=copy.deepcopy(self.optimizer.state_dict()),probabilities=self.probabilities(policy))

    def small_imitation(self,model):
        if not self.rule.get('bc_steps',1):return 0.
        loss=None
        for _ in range(int(self.rule.get('bc_steps',1))):
            if self.imitation_mode=='terminal_stops':
                # Rehearse only verified final braking. Moving teacher actions
                # can pull a repaired policy back toward an older maneuver.
                if self.rule.get('terminal_stops_full_batch', False):
                    obs = self.x[self.fixed_stops]
                else:
                    weights=self.weights*self.fixed_stops
                    indices=torch.multinomial(weights,int(self.rule.get('batch_size',256)),replacement=True,generator=self.generator)
                    obs = self.x[indices]
                speed=model.policy.get_distribution(obs).distribution[1]
                loss=-speed.log_prob(torch.full((len(obs),),self.stop_index,device=model.device)).mean()
                self.optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters,model.max_grad_norm);self.optimizer.step()
                continue
            indices=torch.multinomial(self.weights,int(self.rule.get('batch_size',256)),replacement=True,generator=self.generator)
            observations, labels = self.x[indices], self.labels[indices]
            if self.extra_size:
                extra = torch.multinomial(self.extra_weights, self.extra_size, replacement=True, generator=self.extra_generator)
                observations = torch.cat((observations[:-self.extra_size], self.extra_x[extra]))
                labels = torch.cat((labels[:-self.extra_size], self.extra_labels[extra]))
            heads=model.policy.get_distribution(observations).distribution
            errors=torch.stack([-head.log_prob(labels[:,i])for i,head in enumerate(heads)],dim=1).mean(1)
            loss=errors.mean()
            direction_weight=float(self.rule.get('direction_loss_weight',0.))
            if direction_weight:
                # Learn the signed motion choice across all speed bins.
                speeds=torch.as_tensor(self.command_speeds,device=model.device)
                selected=torch.sign(speeds[labels[:,1]])
                same_direction=torch.sign(speeds)[None,:]==selected[:,None]
                direction_probability=(heads[1].probs*same_direction).sum(1)
                loss-=direction_weight*direction_probability.clamp_min(1e-8).log().mean()
            self.optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters,model.max_grad_norm);self.optimizer.step()
        return float(loss.detach())if loss is not None else 0.

    def finish(self,model,before,*,bc_loss=0.):
        policy=model.policy;proposed={n:p.detach().clone()for n,p in self.named}
        allowed=int(self.rule.get('allowed_stop_flips',0));limit=float(self.rule.get('max_kl',.01))
        reference_stop_count=int(self.fixed_stops.sum());alpha=1.;accepted=False
        with torch.no_grad():
            for alpha in (1.,.5,.25,.125,.0625,.03125,0.):
                for n,p in self.named:p.copy_(before['values'][n]+alpha*(proposed[n]-before['values'][n]))
                probs=self.probabilities(policy);kl=float(probability_kl(before['probabilities'],probs))
                flips=int(((probs[1].argmax(1)!=self.stop_index)&self.fixed_stops).sum())
                if kl<=limit+1e-9 and flips<=allowed:accepted=True;break
        if not accepted:
            raise RuntimeError('Pre-update actor already violates its frozen stop guard')
        if alpha<1.:
            # Do not retain momentum from a rejected full actor step. Critics
            # keep the ordinary PPO optimizer updates and all collected data.
            for n,p in self.named:
                previous=before['optimizer'][n]
                if previous is None:policy.optimizer.state.pop(p,None)
                else:policy.optimizer.state[p]=copy.deepcopy(previous)
            self.optimizer.load_state_dict(before['bc_optimizer'])
            if alpha==0. and self.imitation_mode=='terminal_stops' and self.rule.get('bc_steps',1):
                # When a cliff-edge stop probe forces alpha=0, apply braking-only
                # margin restoration from before['values'] so the actor does not
                # remain permanently frozen on future rounds.
                bc_loss=self.small_imitation(model)
                with torch.no_grad():
                    r_probs=self.probabilities(policy)
                    r_kl=float(probability_kl(before['probabilities'],r_probs))
                    r_flips=int(((r_probs[1].argmax(1)!=self.stop_index)&self.fixed_stops).sum())
                    if r_kl<=limit+1e-9 and r_flips<=allowed:
                        kl,flips=r_kl,r_flips
                    else:
                        for n,p in self.named:p.copy_(before['values'][n])
                        self.optimizer.load_state_dict(before['bc_optimizer'])
        self.updates+=1
        self.last=dict(actor_step_fraction=alpha,probe_kl=kl,reference_stop_flips=flips,
            reference_stop_probes=reference_stop_count,bc_loss=bc_loss,guard_updates=self.updates)
        for key,value in self.last.items():model.logger.record('stability/'+key,value)
        return self.last


class GuardedPPO(TimedPPO):
    def _excluded_save_params(self):
        return super()._excluded_save_params()+['_actor_update_guard']

    def configure_guard(self,config,norm):
        rule=config['training'].get('stability_guard')
        if not rule:self._actor_update_guard=None;return
        old=getattr(self,'_actor_update_guard',None)
        if old is None or old.rule!=rule:self._actor_update_guard=ActorUpdateGuard(self,config,norm)

    def train(self):
        guard=getattr(self,'_actor_update_guard',None)
        before=guard.begin(self)if guard else None
        actor_clip=guard.rule.get('actor_max_grad_norm') if guard else None
        if actor_clip is not None:
            actor_clip=float(actor_clip)
            if not np.isfinite(actor_clip) or actor_clip<=0:
                raise ValueError('Invalid actor_max_grad_norm')
            with separate_actor_critic_grad_clip(self.policy, actor_clip):
                super().train()
        else:
            super().train()
        if guard:
            loss=guard.small_imitation(self)
            guard.finish(self,before,bc_loss=loss)
