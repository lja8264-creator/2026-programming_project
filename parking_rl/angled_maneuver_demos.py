"""Executed angled reverse/forward/reverse correction labels, offline only.

No parking geometry, termination, reward, start bank or actuator is relaxed.
Kinematic feasibility is only a proposal; a full guarded-Gym success is required.
"""
import argparse
import copy
import itertools
import json
import math
from pathlib import Path
import numpy as np
from .env import load_config
from .generalization_env import GeneralizationParkingEnv
from .parallel_planner import ParallelPlanner
from .response_reference import ResponseReference, reference_observation
from .ordinary_transfer import reference_action
from .parallel_refinement import terminal_command, reserved
from .hybrid_expert import write_dataset
from .geometry import rotation, wrap, intersects, box
from .model import State, footprint
from .learning import write_json
from .study_sampling import pose_key


def candidates(config, per_target=24, curvature_fractions=None):
    fractions = [.4, .65, .85] if curvature_fractions is None else list(curvature_fractions)
    if not fractions or any(not math.isfinite(f) or not 0 < f <= 1. for f in fractions):
        raise ValueError('Finite reachable curvature fractions in (0, 1] required')
    result = []
    for index, bay in enumerate(config['layout']['bays']):
        if not bay['id'].startswith('angled_'): continue
        env = GeneralizationParkingEnv(config)
        try:
            anchor = next(r for r in config['direct_ppo']['training_starts'] if r['bay_index'] == index)
            env.reset(options=anchor); checker = ParallelPlanner(env, margin=.025)
            if env.soft_boundary_active():
                checker.drivable = copy.copy(env.drivable); checker.drivable.margin = 0.
            found = []
            for a, b, c, fraction, side in itertools.product([.6, 1., 1.6, 2.4, 3.2, 4.],
                    [.25, .4, .6], [.5, .8, 1.2], fractions, [-1., 1.]):
                curvature = side*checker.curvature_limit*fraction
                parts = [(1, 0., a), (-1, curvature, b), (1, -curvature, c)]
                points = [np.zeros(3)]; paths = []
                for direction, k, length in parts:
                    paths.extend(checker.advance(points[-1], direction*length*t, k)
                                 for t in np.linspace(0., 1., math.ceil(length/.05)+1))
                    points.append(checker.advance(points[-1], direction*length, k))
                if not checker.valid(paths).all(): continue
                initial = points[-1]; xy = env.goal[:2] + rotation(env.goal[2]) @ initial[:2]
                state = dict(x=float(xy[0]), y=float(xy[1]), yaw=wrap(env.goal[2]+initial[2]),
                             speed=0., steer=0., gear=1)
                whole = not intersects(footprint(State(**state), env.c), box(env.bay))
                plan = dict(initial=initial.tolist(), segments=[dict(pose=points[q].tolist(),
                    direction=-parts[q][0], curvature=parts[q][1], distance=parts[q][2]) for q in (2, 1, 0)])
                found.append(dict(target_id=bay['id'], scope='whole_maneuver' if whole else 'partial',
                    parameters=[a, b, c, fraction, side], plan=plan, options=dict(stage=3, bay_index=index,
                    start_kind='angled_multi_point_expert', randomize_guard=True, state=state)))
            found.sort(key=lambda r: (r['scope'] != 'whole_maneuver', sum(s['distance'] for s in r['plan']['segments'])))
            result.extend(found[:per_target])
            print(json.dumps(dict(target=bay['id'], feasible=len(found),
                whole=sum(r['scope'] == 'whole_maneuver' for r in found))), flush=True)
        finally: env.close()
    return result


def correction_evidence(initial, states, goal):
    phases = []; previous = dict(initial); turn = rotation(goal[2])
    def alignment(state):
        local = (np.array([state['x'], state['y']])-goal[:2]) @ turn
        return abs(float(local[1])), abs(wrap(state['yaw']-goal[2]))
    for state in states:
        distance = math.hypot(state['x']-previous['x'], state['y']-previous['y'])
        direction = 1 if state['speed'] > .03 else -1 if state['speed'] < -.03 else 0
        if direction and distance > 1e-6:
            if not phases or phases[-1]['direction'] != direction:
                phases.append(dict(direction=direction, distance=0., before=alignment(previous)))
            phases[-1]['distance'] += distance; phases[-1]['after'] = alignment(state)
        previous = state
    for index in range(1, len(phases)-1):
        a, b, c = phases[index-1:index+2]
        if [a['direction'], b['direction'], c['direction']] != [-1, 1, -1]: continue
        improved = b['before'][0]-b['after'][0] > .015 or b['before'][1]-b['after'][1] > .015
        if min(a['distance'], b['distance'], c['distance']) >= .10 and improved:
            return True, phases
    return False, phases


def replay(config, proposal, seed, speed=.15):
    env = GeneralizationParkingEnv(config); row = dict(accepted=False, seed=seed,
        options=copy.deepcopy(proposal['options']), plan=proposal['plan'], target_id=proposal['target_id'],
        planner_only_success=False, vehicle_commands_sent=False,
        expert='Executed angled reverse-forward-reverse pose correction')
    observations, actions, rewards, states = [], [], [], []
    try:
        obs, info = env.reset(seed=seed, options=proposal['options'])
        row.update(initial=env.state.to_dict(), scope='partial' if intersects(footprint(env.state, env.c), box(env.bay)) else 'whole_maneuver')
        if not env.bay['id'].startswith('angled_') or env.parking_geometry():
            raise ValueError('An unfinished angled maneuver is required')
        follower = ResponseReference(env.c, proposal['plan'], speed=speed, decision_dt=env.sim['dt'],
            feedback=dict(stop_hold_s=.5, heading_gain=1.2, cross_track_gain=.8, progress_mode='position'))
        for _ in range(math.ceil(env.sim['horizon']/env.sim['dt'])+2):
            command = follower.predict(reference_observation(env.estimate, obs))[0]
            if follower.index >= len(follower.segments):
                command = terminal_command(env)
                if command is None: command = np.zeros(2, np.float32)
            action = reference_action(env, command)
            observations.append(obs.copy()); actions.append(action.copy())
            obs, reward, term, trunc, info = env.step(action)
            rewards.append(reward); states.append(info['state'])
            if term or trunc: break
        corrected, phases = correction_evidence(row['initial'], states, env.goal)
        row.update({k: info[k] for k in ('reason', 'position_error', 'angle_error', 'elapsed', 'line_crossings', 'gear_switches')})
        row.update(corrective_motion_verified=corrected, motion_phases=phases, decisions=len(actions),
                   accepted=info['reason'] == 'success' and info['line_crossings'] == 0 and corrected)
        return row, dict(observations=np.asarray(observations, np.float32), actions=np.asarray(actions, np.int64),
                         rewards=np.asarray(rewards, np.float32), states=states)
    except (ValueError, RuntimeError) as error:
        row['error'] = str(error); return row, None
    finally: env.close()


def collect(project, per_split=4):
    project = Path(project); config = load_config(project/'config.yaml'); root = project/'angled'
    if root.exists(): raise ValueError('Preserve previous angled labels')
    root.mkdir(); proposal_path = project/'angled_candidate_plans.json'
    if proposal_path.exists(): proposals = json.loads(proposal_path.read_text())
    else:
        proposals = candidates(config); write_json(proposal_path, proposals)
    attempts, accepted = [], []; seen = reserved(config)
    targets = sorted({r['target_id'] for r in proposals})
    for target in targets:
        rows = [r for r in proposals if r['target_id'] == target]
        for split, offset in [('train', 0), ('dev', 1)]:
            for candidate in rows[offset::2]:
                if (project/'STOP').exists(): raise InterruptedError('Angled expert collection stopped')
                key = pose_key(candidate['options'])
                if key in seen: continue
                seen.add(key)
                row, data = replay(config, candidate, 20261118000+len(attempts))
                row.update(split=split, collection_origin='executed_angled_correction')
                if row['accepted']:
                    write_json(root/'trajectories'/f'{len(accepted):03d}.json', dict(initial=row['initial'],
                        states=data['states'], actions=data['actions'].tolist()))
                    accepted.append((row, data))
                attempts.append(row)
                write_json(root/'collection_progress.json', dict(attempts=attempts, accepted=len(accepted)))
                print(json.dumps({k: row.get(k) for k in ('target_id', 'scope', 'split', 'accepted', 'reason', 'gear_switches', 'corrective_motion_verified')}), flush=True)
                if sum(r['target_id'] == target and r['split'] == split for r, _ in accepted) >= per_split: break
    for split in ('train', 'dev'):
        if len({r['target_id'] for r, _ in accepted if r['split'] == split}) < 2:
            raise ValueError('Need verified multi-direction correction in multiple angled bays for train/dev')
    result = write_dataset(root, config, accepted, attempts)
    result.update(expert='Guarded-Gym angled reverse-forward-reverse correction successes',
        covered_targets=sorted({r['target_id'] for r, _ in accepted}),
        missing_targets=sorted({b['id'] for b in config['layout']['bays'] if b['id'].startswith('angled_')} - {r['target_id'] for r, _ in accepted}),
        corrective_motion_required=True, original_reset_bank_unchanged=True)
    write_json(root/'dataset.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--project', required=True)
    p.add_argument('--per-split', type=int, default=4); args = p.parse_args(); collect(args.project, args.per_split)


if __name__ == '__main__': main()
