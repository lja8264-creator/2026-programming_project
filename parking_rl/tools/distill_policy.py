"""Re-normalise observations and copy an existing PPO policy into a fresh network.

Pure-PPO workflow (no planner, no demonstrations from other controllers):
  1. Roll out the existing (teacher) PPO policy in the training distribution and record
     the raw observations it actually visits (plus the stability stop probes).
  2. Fit new observation-normalisation statistics on those states, so aisle/turning
     states are no longer clipped at +-10 like the frozen early-stage statistics.
  3. Train a fresh SiLU actor-critic to match the teacher's action distribution
     (KL on both categorical heads) and its value estimate; one DAgger round relabels
     states visited by the student itself.
  4. Save a normal bundle (model.zip / vecnormalize.pkl / config.yaml / metadata.json)
     that the existing PPO training and evaluation code can resume from.

Usage:
  python rear_parking/tools/distill_policy.py --config CONFIG --teacher BUNDLE --output NEW_DIR
"""
import argparse
import copy
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

DEFAULT_ARCH = dict(pi=[256, 256], vf=[256, 256])


def _collect_worker(args):
    cfg, teacher_dir, student_dir, seed, n_states = args
    torch.set_num_threads(1)
    from parking_rl.learning import load_policy
    from parking_rl.multimap_env import MultiMapParkingEnv
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    teacher, tnorm = load_policy(teacher_dir, cfg, 'cpu')
    actor, anorm = teacher, tnorm
    if student_dir is not None:
        actor = PPO.load(Path(student_dir) / 'model.zip', device='cpu')
        anorm = VecNormalize.load(Path(student_dir) / 'vecnormalize.pkl', DummyVecEnv([lambda: MultiMapParkingEnv(cfg)]))
        anorm.training = False; anorm.norm_reward = False
    env = MultiMapParkingEnv(cfg)
    if hasattr(env, 'set_worker_index'):
        env.set_worker_index(seed % 8, 8)
    rows = []; outcomes = {}
    obs, _ = env.reset(seed=seed)
    while len(rows) < n_states:
        rows.append(np.asarray(obs, np.float32).copy())
        action, _ = actor.predict(anorm.normalize_obs(obs), deterministic=False)
        obs, _, term, trunc, info = env.step(action)
        if term or trunc:
            outcomes[info['reason']] = outcomes.get(info['reason'], 0) + 1
            obs, _ = env.reset()
    env.close()
    return np.stack(rows), outcomes


def collect(cfg, teacher_dir, n_states, workers, seed, student_dir=None):
    per = int(math.ceil(n_states / workers))
    jobs = [(cfg, str(teacher_dir), None if student_dir is None else str(student_dir), seed + 7919 * i, per)
            for i in range(workers)]
    with mp.get_context('spawn').Pool(workers) as pool:
        parts = pool.map(_collect_worker, jobs)
    outcomes = {}
    for _, o in parts:
        for k, v in o.items():
            outcomes[k] = outcomes.get(k, 0) + v
    return np.concatenate([p for p, _ in parts])[:n_states], outcomes


def teacher_targets(teacher, tnorm, raw, batch=4096):
    probs = [[], []]; values = []
    with torch.no_grad():
        for i in range(0, len(raw), batch):
            x = torch.as_tensor(tnorm.normalize_obs(raw[i:i + batch].copy()), dtype=torch.float32)
            heads = teacher.policy.get_distribution(x).distribution
            for h, d in enumerate(heads):
                probs[h].append(d.probs.clone())
            values.append(teacher.policy.predict_values(x).squeeze(-1).clone())
    return [torch.cat(p) for p in probs], torch.cat(values)


def fit(student, xs, tprobs, tvalues, weights, epochs, lr, batch=2048, log=print):
    pol = student.policy
    pol.set_training_mode(True)
    opt = torch.optim.Adam(pol.parameters(), lr=lr)
    n = len(xs)
    total = epochs * int(math.ceil(n / batch))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=lr * .05)
    vstd = float(tvalues.std().clamp_min(1e-3)); vmean = float(tvalues.mean())
    w = weights / weights.mean()
    for ep in range(epochs):
        perm = torch.randperm(n)
        kl_sum = 0.; v_sum = 0.
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            x = xs[idx]
            heads = pol.get_distribution(x).distribution
            kl = 0.
            for h, d in enumerate(heads):
                pt = tprobs[h][idx]
                kl = kl + (pt * (pt.clamp_min(1e-9).log() - d.logits)).sum(-1)
            vpred = pol.predict_values(x).squeeze(-1)
            vloss = ((vpred - tvalues[idx]) / vstd) ** 2
            loss = (w[idx] * (kl + .5 * vloss)).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(pol.parameters(), 1.)
            opt.step(); sched.step()
            kl_sum += float((w[idx] * kl).sum()); v_sum += float((w[idx] * vloss).sum())
        if ep % 5 == 0 or ep == epochs - 1:
            log(f'    epoch {ep:3d}  KL={kl_sum / n:.4f}  value_mse/std^2={v_sum / n:.4f}')
    pol.set_training_mode(False)
    del vmean


def agreement(student, xs, tprobs, tvalues):
    with torch.no_grad():
        heads = student.policy.get_distribution(xs).distribution
        acc = [float((d.probs.argmax(-1) == tprobs[h].argmax(-1)).float().mean()) for h, d in enumerate(heads)]
        kl = sum(float((tprobs[h] * (tprobs[h].clamp_min(1e-9).log() - d.logits)).sum(-1).mean())
                 for h, d in enumerate(heads))
        v = student.policy.predict_values(xs).squeeze(-1)
        corr = float(np.corrcoef(v.numpy(), tvalues.numpy())[0, 1])
    return dict(steer_argmax_agree=acc[0], speed_argmax_agree=acc[1], kl=kl, value_corr=corr)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', required=True)
    p.add_argument('--teacher', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--states', type=int, default=96000)
    p.add_argument('--dagger-states', type=int, default=48000)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--seed', type=int, default=20261204)
    p.add_argument('--var-floor', type=float, default=1e-4)
    a = p.parse_args()

    from parking_rl.env import load_config
    from parking_rl.learning import load_policy, save_bundle, write_json
    from parking_rl.multimap_env import MultiMapParkingEnv
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    out = Path(a.output)
    if out.exists():
        raise SystemExit(f'Output exists: {out}')
    out.mkdir(parents=True)
    cfg = load_config(a.config)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    report = dict(teacher=str(a.teacher), config=str(a.config), arch=DEFAULT_ARCH, activation='SiLU')
    log_f = (out / 'distill.log').open('w')

    def log(msg):
        print(msg, flush=True); log_f.write(msg + '\n'); log_f.flush()

    t0 = time.time()
    log(f'[1] collecting {a.states} teacher-visited states with {a.workers} workers')
    raw, outcomes = collect(cfg, a.teacher, a.states, a.workers, a.seed)
    log(f'    collected {len(raw)} states in {time.time() - t0:.0f}s, teacher episode outcomes={outcomes}')
    report['teacher_rollout_outcomes'] = outcomes
    probes = cfg['training'].get('stability_guard', {}).get('dataset')
    probe_raw = None
    if probes:
        with np.load(probes) as d:
            probe_raw = np.asarray(d['observations'], np.float32)
        log(f'    + {len(probe_raw)} stability stop probes')

    teacher, tnorm = load_policy(a.teacher, cfg, 'cpu')
    fit_raw = raw if probe_raw is None else np.concatenate([raw, probe_raw])
    mean = fit_raw.mean(0).astype(np.float64)
    var = np.maximum(fit_raw.var(0).astype(np.float64), a.var_floor)
    old_clip = float(np.mean(np.abs(tnorm.normalize_obs(raw[:20000].copy())) >= tnorm.clip_obs - 1e-6))
    norm = VecNormalize(DummyVecEnv([lambda: MultiMapParkingEnv(cfg)]), norm_obs=True, norm_reward=False,
                        clip_obs=tnorm.clip_obs, training=False)
    norm.obs_rms.mean = mean; norm.obs_rms.var = var; norm.obs_rms.count = float(len(fit_raw))
    new_clip = float(np.mean(np.abs(norm.normalize_obs(raw[:20000].copy())) >= norm.clip_obs - 1e-6))
    log(f'[2] new normalisation: clipped-input fraction old={old_clip:.4f} -> new={new_clip:.4f}')
    report['clipped_fraction'] = dict(old=old_clip, new=new_clip)

    cfg_student = copy.deepcopy(cfg)
    student = PPO('MlpPolicy', norm, device='cpu', seed=a.seed,
                  learning_rate=cfg['training']['learning_rate'], n_steps=cfg['training']['n_steps'],
                  batch_size=cfg['training']['batch_size'], n_epochs=cfg['training']['n_epochs'],
                  gamma=cfg['training']['gamma'], gae_lambda=cfg['training']['gae_lambda'],
                  ent_coef=cfg['training']['ent_coef'],
                  policy_kwargs=dict(net_arch=DEFAULT_ARCH, activation_fn=nn.SiLU), verbose=0)
    student.num_timesteps = int(json.loads((Path(a.teacher) / 'metadata.json').read_text())['timesteps'])

    def dataset(raw_states, probe_weight=20.):
        tp, tv = teacher_targets(teacher, tnorm, raw_states)
        xs = torch.as_tensor(norm.normalize_obs(raw_states.copy()), dtype=torch.float32)
        w = torch.ones(len(raw_states))
        dist = np.linalg.norm(raw_states[:, :2] * 12., axis=1)
        w = w * torch.as_tensor(np.where(dist < .8, 3., 1.), dtype=torch.float32)
        return xs, tp, tv, w

    all_raw = fit_raw
    rng = np.random.default_rng(a.seed)
    hold = rng.random(len(raw)) < .05
    xs, tp, tv, w = dataset(all_raw)
    if probe_raw is not None:
        w[len(raw):] = 20.
    train_mask = torch.ones(len(all_raw), dtype=torch.bool); train_mask[:len(raw)][torch.as_tensor(hold)] = False
    log(f'[3] distilling into fresh {DEFAULT_ARCH} SiLU network ({int(train_mask.sum())} train states)')
    fit(student, xs[train_mask], [t[train_mask] for t in tp], tv[train_mask], w[train_mask], a.epochs, a.lr, log=log)
    hm = torch.zeros(len(all_raw), dtype=torch.bool); hm[:len(raw)] = torch.as_tensor(hold)
    report['agreement_round1_heldout'] = agreement(student, xs[hm], [t[hm] for t in tp], tv[hm])
    log(f'    held-out agreement: {report["agreement_round1_heldout"]}')

    tmp = out / '_round1'
    save_bundle(student, cfg_student, tmp, norm)
    if a.dagger_states > 0:
        log(f'[4] DAgger: {a.dagger_states} states visited by the student, relabelled by the teacher')
        draw, dout = collect(cfg, a.teacher, a.dagger_states, a.workers, a.seed + 1, student_dir=tmp)
        log(f'    student rollout outcomes={dout}')
        report['student_round1_rollout_outcomes'] = dout
        all_raw = np.concatenate([all_raw, draw])
        xs, tp, tv, w = dataset(all_raw)
        if probe_raw is not None:
            w[len(raw):len(raw) + len(probe_raw)] = 20.
        train_mask = torch.ones(len(all_raw), dtype=torch.bool); train_mask[:len(raw)][torch.as_tensor(hold)] = False
        fit(student, xs[train_mask], [t[train_mask] for t in tp], tv[train_mask], w[train_mask],
            max(10, a.epochs // 2), a.lr * .3, log=log)
        hm = torch.zeros(len(all_raw), dtype=torch.bool); hm[:len(raw)] = torch.as_tensor(hold)
        report['agreement_final_heldout'] = agreement(student, xs[hm], [t[hm] for t in tp], tv[hm])
        log(f'    held-out agreement: {report["agreement_final_heldout"]}')
    if probe_raw is not None:
        with np.load(probes) as d:
            term = np.asarray(d['terminal_stop'], bool)
        stop_idx = int(np.argmin(np.abs(cfg['simulation']['action_encoding']['speed'])))
        with torch.no_grad():
            xp = torch.as_tensor(norm.normalize_obs(probe_raw.copy()), dtype=torch.float32)
            ps = student.policy.get_distribution(xp).distribution[1].probs[:, stop_idx]
            xt = torch.as_tensor(tnorm.normalize_obs(probe_raw.copy()), dtype=torch.float32)
            pt = teacher.policy.get_distribution(xt).distribution[1].probs[:, stop_idx]
        verified = (pt[torch.as_tensor(term)] >= .8)
        report['stop_probes'] = dict(
            teacher_verified=int(verified.sum()),
            student_argmax_stop_on_verified=int((ps[torch.as_tensor(term)][verified] >= .5).sum()),
            student_p_stop_ge_0p8_on_verified=int((ps[torch.as_tensor(term)][verified] >= .8).sum()))
        log(f'    stop probes: {report["stop_probes"]}')
    save_bundle(student, cfg_student, out / 'final', norm)
    report['seconds'] = round(time.time() - t0, 1)
    write_json(out / 'distill_report.json', report)
    log(f'[done] saved {out / "final"} in {report["seconds"]}s')


if __name__ == '__main__':
    main()
