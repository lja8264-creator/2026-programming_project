"""Verified maneuver replay after PPO updates, scoped to the requested actor.

No environment/reward/reset changes. Optimizer gradients for other actors and
all critics are None, so their Adam momentum cannot move them during replay.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Categorical, kl_divergence
from .parallel_residual_policy import ParallelResidualPolicy


class TaskRehearsal:
    def __init__(self, config, norm, policy, clock=0):
        from .learning import fingerprint
        self.tasks = {}; self.statistics = {}
        rules = config['training'].get('task_rehearsal') or {}
        if not isinstance(policy, ParallelResidualPolicy) or not policy.parallel_spec.get('separate_actor'):
            raise ValueError('Task rehearsal requires the existing independent parallel actor')
        if norm is not None and not config['training'].get('freeze_obs_normalization', False):
            raise ValueError('Rehearsal preserves the existing frozen observation normalization')
        width = len(fingerprint(config)['names'])
        for task, rule in rules.items():
            if task not in ('parallel', 'angled'): raise ValueError('Unknown rehearsal task')
            directory = Path(rule['dataset']); path = directory/'train.npz'
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            desc = json.loads((directory/'dataset.json').read_text())
            if digest != rule['sha256'] or digest != desc['splits']['train']['sha256']:
                raise ValueError('Rehearsal dataset hash differs')
            if desc['preprocessing'] != fingerprint(config): raise ValueError('Rehearsal schema differs')
            train = [r for r in desc['episodes'] if r['split'] == 'train']
            targets = {b['id'] for b in config['layout']['bays'] if
                (b.get('parking_style') == 'parallel' if task == 'parallel' else b['id'].startswith('angled_'))}
            if not train or any(r['target_id'] not in targets or not r.get('accepted') or
                    r.get('reason') != 'success' or r.get('line_crossings') != 0 or
                    r.get('planner_only_success', True) for r in train):
                raise ValueError('Rehearsal accepts completed task-specific demonstrations only')
            if task == 'angled' and any(not r.get('corrective_motion_verified') for r in train):
                raise ValueError('Angled rehearsal needs executed reverse-forward-reverse corrections')
            with np.load(path) as data:
                raw = data['observations'].copy(); actions = data['actions'].copy()
                weights = data['sampling_weights'].copy(); ids = data['episode_ids'].copy()
            from .action_codec import decode
            decode(config, actions)
            if raw.shape != (len(actions), width) or not np.isfinite(raw).all():
                raise ValueError('Invalid rehearsal observation shape')
            if weights.shape != (len(raw),) or not np.isfinite(weights).all() or np.any(weights <= 0):
                raise ValueError('Invalid rehearsal sample weights')
            if set(np.unique(ids)) != {r['npz_episode_id'] for r in train}:
                raise ValueError('Rehearsal episode ledger differs from label arrays')
            steps, batch, coefficient = rule['steps'], rule['batch_size'], rule['coefficient']
            if not isinstance(steps, int) or steps <= 0 or not isinstance(batch, int) or batch <= 0 or not np.isfinite(coefficient) or coefficient <= 0:
                raise ValueError('Invalid rehearsal update settings')
            x = torch.as_tensor(norm.normalize_obs(raw.copy()) if norm else raw, dtype=torch.float32, device=policy.device)
            mask = policy.parallel_mask(x).flatten()
            if bool(mask.all()) != (task == 'parallel') or task == 'angled' and bool(mask.any()):
                raise ValueError('Rehearsal observations route to the wrong actor')
            prefixes = ('parallel_actor.', 'parallel_action_net.', 'parallel_head.') if task == 'parallel' else ('mlp_extractor.policy_net.', 'action_net.')
            parameters = [p for name, p in policy.named_parameters() if name.startswith(prefixes)]
            if not parameters: raise ValueError('Requested rehearsal actor is missing')
            generator = torch.Generator(device=policy.device)
            generator.manual_seed(int(config['training']['seed']) + int(clock) + sum(map(ord, task)))
            item = dict(x=x, y=torch.as_tensor(actions, dtype=torch.long, device=policy.device),
                probabilities=torch.as_tensor(weights/weights.sum(), dtype=torch.float32, device=policy.device),
                parameters=parameters, selected={id(p) for p in parameters}, rule=dict(rule), generator=generator)
            if task == 'angled':
                guard = Path(rule['preserve_dataset'])
                if hashlib.sha256(guard.read_bytes()).hexdigest() != rule['preserve_sha256']:
                    raise ValueError('Ordinary preservation dataset hash differs')
                with np.load(guard) as data: observed = data['observations'].copy()
                if observed.ndim != 2 or observed.shape[1] != width or not len(observed) or not np.isfinite(observed).all():
                    raise ValueError('Invalid ordinary preservation observations')
                guard_x = torch.as_tensor(norm.normalize_obs(observed.copy()) if norm else observed, dtype=torch.float32, device=policy.device)
                if policy.parallel_mask(guard_x).any(): raise ValueError('Ordinary preservation input contains parallel targets')
                if not np.isfinite(rule['preserve_coefficient']) or rule['preserve_coefficient'] <= 0:
                    raise ValueError('Ordinary preservation weight must be positive')
                item['guard_x'] = guard_x
            self.tasks[task] = item
            self.statistics[task] = dict(updates=0, samples=0, loss=None, preservation_kl=None, dataset_sha256=digest)

    def apply(self, model):
        policy = model.policy
        for task, item in self.tasks.items():
            rule = item['rule']; guard_x = None; old_probs = None
            if 'guard_x' in item:
                indices = torch.randint(len(item['guard_x']), (rule['batch_size'],), generator=item['generator'], device=policy.device)
                guard_x = item['guard_x'][indices]
                with torch.no_grad():
                    old_probs = [h.probs.detach().clone() for h in policy.get_distribution(guard_x).distribution]
            for _ in range(rule['steps']):
                indices = torch.multinomial(item['probabilities'], rule['batch_size'], replacement=True, generator=item['generator'])
                heads = policy.get_distribution(item['x'][indices]).distribution
                labels = item['y'][indices]
                supervised = (-heads[0].log_prob(labels[:, 0]) - 2*heads[1].log_prob(labels[:, 1])).mean()/3
                preservation = torch.zeros((), device=policy.device)
                if guard_x is not None:
                    guard_heads = policy.get_distribution(guard_x).distribution
                    preservation = torch.stack([kl_divergence(Categorical(probs=old), new).mean()
                                                for old, new in zip(old_probs, guard_heads)]).mean()
                loss = rule['coefficient']*supervised + rule.get('preserve_coefficient', 0.)*preservation
                if not torch.isfinite(loss): raise RuntimeError('Nonfinite task rehearsal loss')
                policy.optimizer.zero_grad(set_to_none=True); loss.backward()
                # Zero gradients are insufficient: Adam's existing momentum
                # can still move unrelated parameters unless grad is None.
                for p in policy.parameters():
                    if id(p) not in item['selected']: p.grad = None
                torch.nn.utils.clip_grad_norm_(item['parameters'], model.max_grad_norm)
                policy.optimizer.step()
                record = self.statistics[task]; record['updates'] += 1; record['samples'] += len(indices)
                record.update(loss=float(supervised.detach()), preservation_kl=float(preservation.detach()))
            for name in ('updates', 'loss', 'preservation_kl'):
                model.logger.record(f'train/rehearsal_{task}_{name}', self.statistics[task][name])
        return self.statistics
