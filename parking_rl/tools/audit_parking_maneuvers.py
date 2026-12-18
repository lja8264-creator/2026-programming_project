"""Reproducible policy-only rollouts with departure and gear-cycle diagnostics."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from parking_rl.env import load_config
from parking_rl.learning import load_policy, fixed_cases, write_json
from parking_rl.multimap_env import MultiMapParkingEnv
from parking_rl.model import footprint
from parking_rl.geometry import box, contained
from parking_rl.reverse_entry_progress import BayEntryProgress


def init(bundle, config, stochastic):
    global env, model, norm, deterministic
    c = load_config(config)
    env = MultiMapParkingEnv(c)
    model, norm = load_policy(bundle, c)
    deterministic = not stochastic


def score(case):
    torch.manual_seed(case['seed'])
    obs, _ = env.reset(seed=case['seed'], options=case['options'])
    entry = BayEntryProgress(box(env.bay), footprint(env.state, env.c), 1.)
    peak = entry.best_fraction
    rows = []
    for _ in range(600):
        x = norm.normalize_obs(obs.copy()) if norm else obs
        action, _ = model.predict(x, deterministic=deterministic)
        with torch.no_grad():
            probs = model.policy.get_distribution(torch.tensor(x[None], dtype=torch.float32)).distribution[1].probs[0].numpy()
        speeds = np.array(env.sim['action_encoding']['speed'])
        p, a = env.errors()
        ready = (p <= env.sim['success_position'] and a <= env.sim['success_angle'] and
                 contained(footprint(env.state, env.c), env.bay,
                           env.sim['containment_margin'] + env.bay.get('boundary_line_width', 0.) / 2))
        before = env.state.to_dict()
        obs, reward, t, u, info = env.step(action)
        fraction = entry.fraction_inside(footprint(env.state, env.c))
        peak = max(peak, fraction)
        rows.append(dict(before=before, after=env.state.to_dict(), action=action.tolist(),
                         ready=bool(ready), fraction=fraction, retreat=peak-fraction,
                         direction_probs=[float(probs[speeds < 0].sum()), float(probs[speeds == 0].sum()), float(probs[speeds > 0].sum())],
                         reward=reward, terms=info['reward_terms'], gear_switches=info['gear_switches']))
        if t or u:
            break
    return dict(case=case['name'], tier=case.get('tier'), options=case['options'], seed=case['seed'],
                target=info['target_id'], style=info['parking_style'], map=info['map_key'],
                reason=info['reason'], elapsed=info['elapsed'], switches=info['gear_switches'],
                crossings=info['line_crossings'], protected=info['protected_stop_seconds'],
                peak=peak, retreat=max(r['retreat'] for r in rows),
                ready_steps=sum(r['ready'] for r in rows), trace=rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('bundle'); p.add_argument('config'); p.add_argument('output')
    p.add_argument('--cases'); p.add_argument('--stochastic', action='store_true')
    p.add_argument('--workers', type=int, default=6)
    a = p.parse_args()
    c = load_config(a.config)
    if a.cases:
        cases = json.loads(Path(a.cases).read_text())
    else:
        mix = c['multimap_training']['entry_mix']
        cases = []
        bundle_config = load_config(Path(a.bundle) / 'config.yaml')
        level = int(bundle_config['multimap_training'].get('parallel_alignment_level', 0))
        for tier, path in [('lower_middle', mix['lower_middle_validation_by_level'][level]),
                           ('medium', mix['validation']), ('upper_middle', mix['upper_middle_validation'])]:
            cases.extend(dict(r, tier=tier) for r in fixed_cases(path))
    with mp.get_context('spawn').Pool(a.workers, initializer=init, initargs=(a.bundle, a.config, a.stochastic)) as pool:
        rows = list(pool.imap(score, cases))
    write_json(a.output, rows)
    for style in sorted(set(r['style'] for r in rows)):
        rs = [r for r in rows if r['style'] == style]
        print(style, dict(cases=len(rs), success=sum(r['reason']=='success' for r in rs),
                         switches=sum(r['switches'] for r in rs), ready_failures=sum(r['ready_steps']>0 and r['reason']!='success' for r in rs),
                         deep_departures=sum(r['peak']>.8 and r['retreat']>.2 for r in rs)), flush=True)


if __name__ == '__main__':
    main()
