"""PPO-only offline fine-tuning from a recorded MORAI stall.

No vehicle commands, planner labels, forced motion or automatic deployment.
Separate reset banks and frozen normalization keep validation independent.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .direct_live import LiveParkingEnv
from .direct_ppo import DirectParkingEnv
from .env import load_config
from .geometry import rotation, wrap
from .learning import TimedPPO, load_policy, save_bundle, train, write_json
from .parallel_evaluation import evaluate_bundle


class RecoveryEnv(DirectParkingEnv, LiveParkingEnv):
    """Training reset bank with the explicitly declared live actuator profile."""


def key(options):
    return (options['bay_index'], *[round(float(options['state'][k]), 7)
            for k in ('x', 'y', 'yaw', 'speed', 'steer', 'gear')])


def make_bank(config, recorded, seed, count):
    rng = np.random.default_rng(seed)
    env = RecoveryEnv(config)
    rows = []
    try:
        env.reset(options=recorded)
        goal = env.goal.copy()
        for _ in range(count * 100):
            row = copy.deepcopy(recorded)
            s = row['state']
            if len(rows) % 3 == 0:
                # Nearby aligned starts supply genuine successes before learning
                # the harder lateral correction. Exclude already successful poses.
                xy = goal[:2] + rotation(goal[2]) @ [rng.uniform(.35, 1.5), rng.uniform(-.15, .15)]
                s.update(x=float(xy[0]), y=float(xy[1]), yaw=float(wrap(goal[2]+rng.uniform(-.08, .08))))
            else:
                s.update(x=s['x']+rng.uniform(-.5, .5), y=s['y']+rng.uniform(-.5, .5),
                         yaw=float(wrap(s['yaw']+rng.uniform(-.15, .15))))
            s.update(speed=0., steer=float(rng.uniform(-config['vehicle']['max_steer'], config['vehicle']['max_steer'])),
                     gear=int(rng.choice([-1, 1])))
            row['start_kind'] = 'recorded_stall_neighborhood'
            try:
                env.reset(options=row)
            except ValueError:
                continue
            if env.success_geometry():
                continue
            rows.append(row)
            if len(rows) == count:
                return rows
        raise RuntimeError('Insufficient valid, non-successful recovery starts')
    finally:
        env.close()


def build(source, runtime, recorded_file, output, workers=4):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    source = Path(source).resolve()
    config = load_config(runtime)
    recorded = json.loads(Path(recorded_file).read_text())['options']
    config['direct_ppo']['balanced_scenarios'] = False
    config['direct_ppo']['live_map_region_veto'] = False
    # Use the same declared actuator override in training and evaluation.
    config['direct_ppo']['live_speed_deadband_mps'] = .01
    t = config['training']
    t.update(num_envs=workers, freeze_obs_normalization=True, curriculum=False,
             use_sde=True, sde_sample_freq=8,
             # Each completed round is evaluated once below, on frozen weights.
             eval_every=10**12, checkpoint_every=4096, eval_episodes=16,
             stop_file=str((out/'STOP').resolve()))
    t.pop('demonstration_anchor', None)
    t.pop('resume_timestep_floor', None)
    banks = {name: make_bank(config, recorded, seed, size) for name, seed, size in
             [('train', 26111001, 128), ('validation', 26111002, 8), ('held_out', 26111003, 16)]}
    banks['train'].append(recorded)
    sets = {name: {key(r) for r in rows} for name, rows in banks.items()}
    if any(sets[a] & sets[b] for a, b in [('train','validation'), ('train','held_out'), ('validation','held_out')]):
        raise ValueError('Reset split overlap')
    config['direct_ppo']['training_starts'] = banks['train']
    (out/'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    for split in ('validation','held_out'):
        write_json(out/f'{split}.json', dict(split=split, cases=[dict(name=f'{split}_{i:03d}',
            seed=26111100+i, stage=3, options=row) for i, row in enumerate(banks[split])]))
    write_json(out/'recorded.json', dict(options=recorded, role='training diagnosis; not held-out evidence'))
    old, norm = load_policy(source, config)
    try:
        if old.use_sde or tuple(old.action_space.shape) != (2,) or norm is None:
            raise ValueError('Recovery currently supports continuous Gaussian PPO only')
        old_std = old.policy.log_std.detach().exp().cpu().tolist()
        model = TimedPPO('MlpPolicy', norm, device=t['device'], seed=t['seed'],
            learning_rate=t['learning_rate'], n_steps=t['n_steps'], batch_size=t['batch_size'],
            n_epochs=t['n_epochs'], gamma=t['gamma'], gae_lambda=t['gae_lambda'],
            ent_coef=t['ent_coef'], target_kl=t.get('target_kl'), use_sde=True,
            sde_sample_freq=8, policy_kwargs=copy.deepcopy(old.policy_kwargs))
        parameters = old.policy.state_dict()
        model.policy.load_state_dict({k:v for k,v in parameters.items() if k!='log_std'}, strict=False)
        env = RecoveryEnv(config)
        try:
            observations = np.asarray([env.reset(options=row)[0] for row in banks['train']], np.float32)
        finally:
            env.close()
        normalized = torch.as_tensor(norm.normalize_obs(observations), device=model.device)
        # Correlated exploration persists across 8 decisions (4s), so a sampled
        # reverse command can produce motion instead of alternating D/R each tick.
        with torch.no_grad():
            latent=model.policy.mlp_extractor.forward_actor(model.policy.extract_features(normalized))
            rms=max(1e-3,float(torch.sqrt(latent.square().sum(1).mean())))
            model.policy.log_std.copy_(torch.log(torch.tensor([.6,.15],device=model.device)/rms).expand_as(model.policy.log_std))
            if not torch.allclose(old.policy._predict(normalized, deterministic=True),
                                  model.policy._predict(normalized, deterministic=True), atol=1e-6):
                raise ValueError('Exploration conversion changed deterministic source actions')
        model.num_timesteps=old.num_timesteps
        save_bundle(model, config, out/'warm_start', norm)
        write_json(out/'experiment.json', dict(source=str(source), recorded_file=str(recorded_file),
            source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},
            prior_exploration_std=old_std, training_exploration_rms_std=[.6,.15],
            exploration='state-dependent correlated Gaussian; resample every 8 decisions',
            deterministic_mean_changed_at_initialization=False, optimizer_moments_reset=True,
            normalization='frozen original statistics', reward_changed=False, success_checks_changed=False,
            execution_profile='LiveParkingEnv, map region veto off, deadband 0.01m/s',
            split_counts={k:len(v) for k,v in banks.items()},
            scope='Local bay recovery research. No MORAI parking or general retention claim.',
            planner_used=False, commands_sent=False, automatic_deployment=False))
    finally:
        if norm is not None:
            norm.close()
    return out


def assess(bundle, config, manifest, output):
    result = evaluate_bundle(bundle, config, manifest['cases'], workers=config['training']['num_envs'],
        env_factory=RecoveryEnv, progress_file=Path(output).with_suffix('.progress.json'))
    write_json(output, result)
    return result


def run(output, rounds=4, steps=4096):
    out = Path(output)
    config = load_config(out/'config.yaml')
    validation = json.loads((out/'validation.json').read_text())
    held = json.loads((out/'held_out.json').read_text())
    if (out/'status.json').exists():
        raise ValueError('Run already started; preserve its results and use a new output')
    begin = time.perf_counter()
    previous = out/'warm_start'
    baseline = assess(previous, config, validation, out/'baseline_validation.json')
    best, best_rate = previous, baseline['aggregate']['success_rate']
    history = []
    for index in range(rounds):
        if (out/'STOP').exists():
            break
        directory = out/f'round_{index:03d}'
        benchmark = train(config, directory, steps, out/'validation.json', previous, RecoveryEnv)
        previous = directory/'final'
        result = assess(previous, config, validation, directory/'local_validation.json')
        result.update(timesteps=json.loads((previous/'metadata.json').read_text())['timesteps'], stage=3)
        # Existing dashboard exporter reads this conventional file. These are
        # the same real evaluation returns, one batch at its actual model step.
        write_json(directory/'validation.json', [result])
        rate = result['aggregate']['success_rate']
        if rate > best_rate:
            best, best_rate = previous, rate
        history.append(dict(round=index, bundle=str(previous), benchmark=benchmark,
                            validation=result['aggregate']))
        write_json(out/'status.json', dict(state='training', completed_rounds=len(history),
            best_bundle=str(best), best_validation_rate=best_rate, history=history,
            commands_sent=False, automatic_deployment=False))
        print(f'Recovery round {index}: validation {rate:.1%}; best {best_rate:.1%}', flush=True)
        if benchmark.get('stop_reason'):
            break
    result = assess(best, config, held, out/'held_out_result.json')
    recorded = json.loads((out/'recorded.json').read_text())['options']
    diagnosis = assess(best, config, dict(cases=[dict(name='recorded_training_stall',stage=3,
        seed=26111199,options=recorded)]), out/'recorded_stall_result.json')
    write_json(out/'status.json', dict(state='complete', completed_rounds=len(history),
        best_bundle=str(best), best_validation_rate=best_rate, history=history,
        held_out=result['aggregate'], recorded_training_stall=diagnosis['aggregate'],
        wall_seconds=time.perf_counter()-begin, commands_sent=False, automatic_deployment=False,
        scope='Local 2D recovery only; broader retention and MORAI remain unverified'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--runtime', required=True)
    parser.add_argument('--recorded', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--steps', type=int, default=4096)
    args = parser.parse_args()
    if min(args.workers,args.rounds,args.steps) < 1:
        parser.error('workers, rounds and steps must be positive')
    build(args.source,args.runtime,args.recorded,args.output,args.workers)
    run(args.output,args.rounds,args.steps)


if __name__ == '__main__':
    main()
