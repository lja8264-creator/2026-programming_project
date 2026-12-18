"""Read-only frozen-policy parking audit; no training or MORAI commands."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from parking_rl.action_codec import decode
from parking_rl.env import ParkingEnv, load_config
from parking_rl.learning import fixed_cases, load_policy
from parking_rl.model import footprint
from parking_rl.providers import observation_contract


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def model_hash(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.policy.state_dict().items()):
        digest.update(key.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def norm_hash(norm):
    if norm is None:
        return None
    digest = hashlib.sha256()
    for value in (norm.obs_rms.mean, norm.obs_rms.var, np.asarray(norm.obs_rms.count)):
        digest.update(value.tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller', required=True, type=Path)
    parser.add_argument('--round', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Use a new audit output directory.')
    args.output.mkdir(parents=True)
    controller = args.controller
    bundle = controller / f'round_{args.round:03d}/final'
    config = load_config(bundle / 'config.yaml')
    launch = load_config(controller / 'launch_config.yaml')
    manifest = Path(launch['auto_training']['profiles'][0]['validation'])
    cases = fixed_cases(manifest)
    reference = json.loads((bundle.parent / 'auto_validation.json').read_text())
    by_case = {row['case']: row for row in reference['episodes']}
    history = json.loads((controller / 'history.json').read_text())
    history = history if isinstance(history, list) else history.get('history', [])
    history = [row for row in history if row['round'] <= args.round]
    recent = history[-20:]
    outcomes = defaultdict(Counter)
    persistent = Counter()
    for row in recent:
        for episode in row['validation']['episodes']:
            outcomes[episode['target_id']][episode['reason']] += 1
            if episode['reason'] != 'success':
                persistent[episode['case']] += 1
    dataset = json.loads((Path(config['recovery']['dataset']) / 'dataset.json').read_text())
    accepted = [row for row in dataset['episodes'] if row.get('accepted') and row.get('split') == 'train']
    demo_coverage = Counter(config['layout']['bays'][row['options']['bay_index']]['id'] for row in accepted)
    coverage = defaultdict(lambda: {'starts': 0, 'steps': 0, 'stopped': 0,
                                    'zero_command': 0, 'terminals': Counter()})
    for number in range(max(1, args.round - 4), args.round + 1):
        run = controller / f'round_{number:03d}'
        folders = [run, *sorted((run / 'workers').glob('env_*'))]
        for folder in folders:
            path = folder / 'start_states.jsonl'
            if path.exists():
                for line in path.open():
                    row = json.loads(line)
                    coverage[(row['target_id'], row['start_kind'])]['starts'] += 1
            path = folder / 'reward_terms.csv'
            if path.exists():
                for row in csv.DictReader(path.open()):
                    group = coverage[(row['target_id'], row['start_kind'])]
                    group['steps'] += 1
                    group['stopped'] += abs(float(row['actual_speed'])) < .03
                    group['zero_command'] += abs(float(row['command_speed'])) < 1e-7
                    if row['reason'] != 'running':
                        group['terminals'][row['reason']] += 1
    coverage_rows = []
    for (target, kind), row in sorted(coverage.items()):
        coverage_rows.append(dict(target=target, start_kind=kind, **row,
                                  stopped_fraction=row['stopped'] / max(1, row['steps']),
                                  zero_command_fraction=row['zero_command'] / max(1, row['steps'])))
    write(args.output / 'training_coverage.json', coverage_rows)
    model, norm = load_policy(bundle, config)
    initial_model, initial_norm = model_hash(model), norm_hash(norm)
    assert norm is None or not norm.training
    names = observation_contract(config)[1]
    env = ParkingEnv(config)
    starts = []
    goals = {}
    try:
        with torch.no_grad():
            for case in cases:
                obs, _ = env.reset(seed=case['seed'], options=case['options'] | {'stage': case['stage']})
                target = env.bay['id']
                normalized = norm.normalize_obs(obs.copy()) if norm else obs
                tensor = model.policy.obs_to_tensor(normalized)[0]
                distribution = model.policy.get_distribution(tensor)
                action = distribution.get_actions(deterministic=True).cpu().numpy()[0]
                command = decode(config, action)
                hidden = model.policy.mlp_extractor.forward_actor(model.policy.extract_features(tensor))
                clip = float(norm.clip_obs) if norm else 1.
                starts.append(dict(case=case['name'], target=target, kind=case['options'].get('start_kind'),
                                   command=command.tolist(),
                                   clipped_features=[names[i] for i in np.flatnonzero(np.abs(normalized) >= clip - 1e-5)],
                                   max_action_probabilities=[float(d.probs.max()) for d in distribution.distribution],
                                   final_actor_saturation_fraction=float((hidden.abs() > .99).float().mean())))
                if target not in goals:
                    env.state.x, env.state.y, env.state.yaw = map(float, env.goal)
                    env.state.speed = env.state.steer = 0.; env.state.gear = -1
                    goals[target] = dict(parking_style=env.bay.get('parking_style', 'rviz_rear'),
                                         success_at_goal=bool(env.success_geometry()),
                                         outside_at_goal=bool(env._outside()),
                                         motion_outside_at_goal=bool(env._motion_outside(footprint(env.state, env.c), 0.)))
        write(args.output / 'initial_policy_actions.json', starts)
        write(args.output / 'goal_geometry_checks.json', goals)
        selected = []
        for target in ['angled_01', 'angled_03', 'angled_06', 'angled_08', 'bay_15',
                       'bay_17', 'bay_23', 'bay_26', 'bay_29', 'bay_32']:
            choices = [case for case in cases if by_case[case['name']]['target_id'] == target]
            timed = [case for case in choices if by_case[case['name']]['reason'] == 'timeout']
            selected.append((timed if target == 'bay_17' and timed else choices)[0])
        replay = []
        for case in selected:
            obs, _ = env.reset(seed=case['seed'], options=case['options'] | {'stage': case['stage']})
            target = env.bay['id']; origin = env.state.pose().copy()
            initial_error = env.errors()
            steps = []; total = 0.
            for _ in range(int(np.ceil(config['simulation']['horizon'] / config['simulation']['dt'])) + 2):
                normalized = norm.normalize_obs(obs.copy()) if norm else obs
                action, _ = model.predict(normalized, deterministic=True)
                _, steer_target, speed_target = env.command_targets(action)
                obs, reward, terminated, truncated, info = env.step(action)
                steps.append(dict(time=info['elapsed'], command=decode(config, action).tolist(),
                                  requested_speed_mps=speed_target, requested_steer_rad=steer_target,
                                  state=info['state'], reward=float(reward), reason=info['reason']))
                total += reward
                if terminated or truncated:
                    break
            expected = by_case[case['name']]
            matched = (info['reason'] == expected['reason'] and
                       abs(info['elapsed'] - expected['elapsed']) < 1e-7 and
                       abs(info['position_error'] - expected['position_error']) < 1e-7)
            summary = dict(case=case['name'], target=target, start_kind=case['options'].get('start_kind'),
                           reason=info['reason'], elapsed_s=info['elapsed'], steps=len(steps), reward=total,
                           initial_position_error_m=initial_error[0], final_position_error_m=info['position_error'],
                           gear_switches=info['gear_switches'],
                           stopped_fraction=sum(abs(row['state']['speed']) < .03 for row in steps) / len(steps),
                           effective_stop_command_fraction=sum(abs(row['requested_speed_mps']) <= config['vehicle'].get('speed_deadband_mps', 0.) for row in steps) / len(steps),
                           displacement_m=float(np.linalg.norm(env.state.pose()[:2] - origin[:2])),
                           matches_saved_evaluation=matched)
            replay.append(summary)
            write(args.output / 'replays' / (case['name'] + '.json'), dict(summary=summary, steps=steps))
            print(json.dumps(summary), flush=True)
        assert model_hash(model) == initial_model
        assert norm_hash(norm) == initial_norm
        assert all(row['matches_saved_evaluation'] for row in replay)
        result = dict(controller=str(controller), round=args.round, bundle=str(bundle),
                      validation_manifest=str(manifest), evaluation=reference['aggregate'],
                      recent_rounds=len(recent), per_target_recent={key: dict(value) for key, value in outcomes.items()},
                      always_failed_cases=sum(n == len(recent) for n in persistent.values()),
                      demonstrations_per_target=dict(demo_coverage), dataset_train_summary=dataset['splits']['train'],
                      training_groups_observed=len(coverage_rows), training_steps_observed=sum(row['steps'] for row in coverage_rows),
                      goal_checks=goals, replay_summaries=replay,
                      demonstration_anchor=config['training'].get('demonstration_anchor'),
                      weights_unchanged=True, normalization_unchanged=True,
                      live_training_modified=False, vehicle_commands_sent=False,
                      held_out_used=False)
        write(args.output / 'summary.json', result)
        print('AUDIT_COMPLETE', str(args.output), flush=True)
    finally:
        env.close()
        if norm is not None:
            norm.close()


if __name__ == '__main__':
    main()
