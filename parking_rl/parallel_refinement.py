"""Isolated parallel BC/DAgger experiment; never edits the running learner.

Expert labels must complete the unchanged guarded environment. The correction
head is gated by observed slot dimensions; original actor/critic stay unchanged
during supervised fitting. Existing mixed-task PPO settings are reused verbatim.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import time
import numpy as np
import torch
from .env import load_config
from .generalization_env import GeneralizationParkingEnv
from .geometry import rotation, wrap, intersects, box, contained
from .model import footprint
from .learning import load_policy, save_bundle, write_json, fingerprint
from .hybrid_expert import capture_state, restore_state, write_dataset
from .parallel_transfer import ParallelExpert
from .parallel_planner import ParallelPlanner, PlannedParallelReference
from .ordinary_transfer import reference_action
from .response_reference import ResponseReference, reference_observation
from .parallel_residual_policy import install, isolate, ParallelResidualPolicy
from .study_sampling import pose_key


def reserved(config):
    paths = {p[k] for p in config['auto_training']['profiles'] for k in ('validation', 'held_out')}
    paths.update(config['auto_training'].get('retention_manifests', []))
    return {pose_key(r['options']) for p in paths for r in json.loads(Path(p).read_text())['cases']}


def warm_start(config, teacher, target, index, dx=0., dy=0., yaw=0.):
    bay_index = next(i for i, b in enumerate(config['layout']['bays']) if b['id'] == target)
    bay = config['layout']['bays'][bay_index]
    if bay.get('parking_style') != 'parallel': raise ValueError('Only parallel targets may be corrected')
    template = PlannedParallelReference(config['vehicle'], teacher.plan)
    local = np.array(teacher.plan['initial'] if index == 0 else template.segments[index - 1]['pose'], float)
    local[:2] += [dx, dy]; local[1:] *= -1.; local[2] += yaw
    goal = np.array([bay['x'], bay['y']]) - rotation(bay['yaw']) @ [(config['vehicle']['front'] - config['vehicle']['rear'])/2, 0.]
    xy = goal + rotation(bay['yaw']) @ local[:2]
    return dict(stage=3, bay_index=bay_index, start_kind='parallel_full_outside', randomize_guard=True,
        state=dict(x=float(xy[0]), y=float(xy[1]), yaw=wrap(bay['yaw'] + local[2]), speed=0., steer=0., gear=1))


def exact_snapshot(env):
    snapshot = capture_state(env)
    for key in ('idle_seconds', '_np_random', 'reset_attempts', 'reset_fallback', 'training_pool'):
        if hasattr(env, key): snapshot['values'][key] = copy.deepcopy(getattr(env, key))
    return snapshot


def terminal_command(env):
    """Observed-goal docking after the archived reference finishes; offline only."""
    xy = (env.estimate.vehicle.pose()[:2] - env.estimate.goal[:2]) @ rotation(env.estimate.goal[2])
    angle = wrap(env.estimate.vehicle.yaw - env.estimate.goal[2])
    margin = env.sim['containment_margin'] + env.bay.get('boundary_line_width', 0.)/2
    body_inside = contained(footprint(env.estimate.vehicle, env.c), env.bay, margin)
    if np.linalg.norm(xy) <= env.sim['success_position'] and abs(angle) <= env.sim['success_angle'] and body_inside:
        return np.array([0., -.08/env.c['max_speed'] if env.state.gear == 1 else 0.], np.float32)
    if abs(xy[1]) > .25 or abs(angle) > .10: return None
    projected = copy.deepcopy(env.estimate.vehicle)
    projected.x, projected.y = env.goal[:2] + rotation(env.goal[2]) @ [0., float(xy[1])]
    projected.yaw = float(env.goal[2])
    if not contained(footprint(projected, env.c), env.bay, margin): return None
    # Small yaw errors can leave a bumper outside although both point and yaw
    # tolerances pass. Execute a checked alignment arc rather than standing at
    # an invalid body pose or changing the real success tolerance.
    if abs(angle) > .01:
        planner = ParallelPlanner(env, margin=.005)
        if env.soft_boundary_active():
            planner.drivable = copy.copy(env.drivable); planner.drivable.margin = 0.
        curvature = math.tan(env.c['max_steer'])/env.c['wheelbase']
        length = abs(angle)/curvature
        pose = np.r_[xy, angle]; choices = []
        for direction in (-1, 1):
            k = -math.copysign(curvature, angle)*direction
            path = [planner.advance(pose, direction*length*t, k) for t in np.linspace(0., 1., 12)]
            if planner.valid(path).all():
                cost = abs(path[-1][0]) + .25*(env.state.gear != direction)
                choices.append((cost, direction, math.atan(env.c['wheelbase']*k)))
        if not choices: return None
        _, direction, steer = min(choices)
        ready = abs(env.state.steer - steer) < .02
        return np.array([steer/env.c['max_steer'], direction*.1/env.c['max_speed'] if ready else 0.], np.float32)
    if abs(env.state.steer) > .02:
        return np.zeros(2, np.float32) if body_inside else None
    # Longitudinal proximity alone is not a parked pose. With a 24 cm
    # lateral offset, stopping at x=10 cm still fails the 25 cm radial goal.
    remaining_x=math.sqrt(max(0.,env.sim['success_position']**2-float(xy[1])**2))
    if remaining_x<.005:return None  # Requires a lateral correction trajectory.
    speed=min(.12,max(.025,1.5*(abs(float(xy[0]))-.5*remaining_x)))
    return np.array([0., -math.copysign(speed, xy[0])/env.c['max_speed']], np.float32)


def lateral_correction_plan(env):
    """Training-only three-leg shunts, accepted only after full Gym replay.

Two equal curved legs separated by an opposite straight leg restore heading
while changing lateral position. Gear changes serve measured pose progress.
"""
    planner=ParallelPlanner(env,margin=0.)
    if env.soft_boundary_active():
        planner.drivable=copy.copy(env.drivable);planner.drivable.margin=0.
    local=(env.state.pose()[:2]-env.goal[:2])@planner.turn
    initial=np.r_[local,wrap(env.state.yaw-env.goal[2])]
    if abs(initial[2])>.10 or abs(initial[1])<.05 or not planner.valid([initial])[0]:return None
    bins=np.asarray(env.sim['action_encoding']['steering'])
    choices=[]
    for fraction in (1.,.75,.5):
        selected=float(bins[np.argmin(abs(bins-math.copysign(fraction,initial[1])))])
        curvature=math.tan(selected*env.c['max_steer'])/env.c['wheelbase']
        for direction in (-1,1):
            for length in (.12,.18,.24,.30,.36,.42,.50,.60):
                pose=initial.copy();segments=[];path=[]
                for d,k,span in [(direction,curvature,length),(-direction,0.,2*length),(direction,-curvature,length)]:
                    path.extend(planner.advance(pose,d*span*t,k)for t in np.linspace(0.,1.,31))
                    pose=path[-1]
                    segments.append(dict(direction=d,curvature=k,distance=span,pose=pose.tolist()))
                gain=abs(initial[1])-abs(pose[1])
                if gain<.008 or not planner.valid(path).all():continue
                cost=float(np.linalg.norm(pose[:2]))+.01*length
                choices.append((cost,dict(initial=initial.tolist(),segments=segments,training_only=True,
                    lateral_gain_m=float(gain))))
    return min(choices,key=lambda item:item[0])[1] if choices else None


def execute(config, teacher, options, seed, index=0, snapshot=None, search=False, timeout=8., goal_docking=False):
    env = GeneralizationParkingEnv(config)
    report = dict(accepted=False, seed=seed, options=copy.deepcopy(options),
        planner_only_success=False, vehicle_commands_sent=False,
        expert='Archived path/residual or Hybrid A*, completed in unchanged guarded Gym')
    x, y, rewards, states = [], [], [], []
    try:
        initial = copy.deepcopy(options)
        if initial['state']['gear'] == 0: initial['state']['gear'] = 1
        obs, info = env.reset(seed=seed, options=initial)
        if snapshot is not None:
            restore_state(env, snapshot); obs = env.observation()
        if env.bay.get('parking_style') != 'parallel': raise ValueError('Ordinary expert labels are not allowed')
        if env.parking_geometry(): raise ValueError('Already parked resets do not teach a maneuver')
        report.update(target_id=env.bay['id'], initial=env.state.to_dict(),
            scope='partial' if intersects(footprint(env.state, env.c), box(env.bay)) else 'whole_maneuver')
        if goal_docking and env.errors()[0] < .8 and terminal_command(env) is not None:
            search = False
        if search:
            planner = ParallelPlanner(env, margin=.01, curvature_scale=1.)
            if env.soft_boundary_active():
                planner.drivable = copy.copy(env.drivable); planner.drivable.margin = 0.
            plan = planner.solve(env.state, max_nodes=30000, max_seconds=timeout, resolution=.06,
                yaw_resolution=.025, length=.25, target_direction=-1, gear_cost=1.5)
            follower = ResponseReference(env.c, plan, speed=.2, decision_dt=env.sim['dt'],
                feedback=dict(stop_hold_s=.5, heading_gain=.8, cross_track_gain=.6, progress_mode='position'))
        else:
            teacher.reset(env, side=-1., speed=.22, start_index=index)
            follower = teacher.controller
        for _ in range(math.ceil(env.sim['horizon']/env.sim['dt']) + 2):
            docking = terminal_command(env) if goal_docking and env.errors()[0] < .8 else None
            if docking is not None:
                action = reference_action(env, docking)
            elif follower.index >= len(follower.segments):
                command = terminal_command(env)
                if command is None:
                    command = np.zeros(2, np.float32)
                action = reference_action(env, command)
            elif search:
                action = reference_action(env, follower.predict(reference_observation(env.estimate, obs))[0])
            else:
                action = teacher.predict(env, obs)
            x.append(obs.copy()); y.append(action.copy())
            obs, reward, term, trunc, info = env.step(action)
            rewards.append(reward); states.append(info['state'])
            if term or trunc: break
        report.update({k: info[k] for k in ('reason', 'position_error', 'angle_error', 'elapsed', 'line_crossings', 'gear_switches')})
        report.update(accepted=info['reason'] == 'success' and info['line_crossings'] == 0, decisions=len(y))
        return report, dict(observations=np.asarray(x, np.float32), actions=np.asarray(y, np.int64),
                           rewards=np.asarray(rewards, np.float32), states=states)
    except (ValueError, RuntimeError) as error:
        report['error'] = str(error)
        return report, None
    finally:
        env.close()


def execute_prefix(config, teacher, options, seed, plan, index=4):
    """Execute an aisle positioning plan, then the verified entry reference.

    Neither segment is injected into the student's observation or reset bank.
    Labels are accepted only if the entire joined maneuver actually succeeds.
    """
    env = GeneralizationParkingEnv(config); x, y, rewards, states = [], [], [], []
    report = dict(accepted=False, seed=seed, options=copy.deepcopy(options),
        planner_only_success=False, vehicle_commands_sent=False,
        expert='Executed aisle positioning plus archived parallel entry and docking')
    try:
        obs, info = env.reset(seed=seed, options=options)
        if env.bay.get('parking_style') != 'parallel': raise ValueError('Parallel targets only')
        if intersects(footprint(env.state, env.c), box(env.bay)):
            raise ValueError('Aisle positioning expert must start wholly outside')
        report.update(target_id=env.bay['id'], initial=env.state.to_dict(), scope='whole_maneuver')
        follower = ResponseReference(env.c, plan, speed=.22, decision_dt=env.sim['dt'],
            feedback=dict(stop_hold_s=.5, heading_gain=1.2, cross_track_gain=.8, progress_mode='position'))
        entered = False
        for _ in range(math.ceil(env.sim['horizon']/env.sim['dt']) + 2):
            if not entered and follower.index >= len(follower.segments) and abs(env.state.speed) < .001:
                teacher.reset(env, side=-1., speed=.22, start_index=index); entered = True
            docking = terminal_command(env) if entered and env.errors()[0] < .8 else None
            if docking is not None:
                action = reference_action(env, docking)
            elif entered:
                action = teacher.predict(env, obs)
            else:
                action = reference_action(env, follower.predict(reference_observation(env.estimate, obs))[0])
            x.append(obs.copy()); y.append(action.copy())
            obs, reward, term, trunc, info = env.step(action)
            rewards.append(reward); states.append(info['state'])
            if term or trunc: break
        report.update({k: info[k] for k in ('reason', 'position_error', 'angle_error', 'elapsed', 'line_crossings', 'gear_switches')})
        report.update(accepted=info['reason'] == 'success' and info['line_crossings'] == 0, decisions=len(y),
                      reached_entry=entered)
        return report, dict(observations=np.asarray(x, np.float32), actions=np.asarray(y, np.int64),
                           rewards=np.asarray(rewards, np.float32), states=states)
    except (ValueError, RuntimeError) as error:
        report['error'] = str(error); return report, None
    finally:
        env.close()


def teacher_for(config):
    spec = config['parallel_transfer']; bundle = Path(spec['teacher_bundle'])
    if hashlib.sha256((bundle/'model.zip').read_bytes()).hexdigest() != spec['teacher_sha256']:
        raise ValueError('Preserved expert hash differs')
    return ParallelExpert(bundle, config)


def validate_labels(config, desc):
    parallel = {b['id'] for b in config['layout']['bays'] if b.get('parking_style') == 'parallel'}
    coverage = {}
    poses = {split: set() for split in ('train', 'dev')}
    for split in poses:
        rows = [r for r in desc['episodes'] if r['split'] == split]
        if any(r['target_id'] not in parallel or not r['accepted'] or r['reason'] != 'success' or
               r['line_crossings'] or r.get('planner_only_success', True) for r in rows):
            raise ValueError('Only completed parallel labels may enter correction')
        coverage[split] = sorted({r['target_id'] for r in rows if r['scope'] == 'whole_maneuver'})
        if len(coverage[split]) < 2: raise ValueError('Need whole-maneuver train/dev success in at least two bays')
        poses[split] = {pose_key(r['options']) for r in rows}
    if poses['train'] & poses['dev']: raise ValueError('Parallel train/dev starts overlap')
    return coverage


def collect(project, per_split=16):
    project = Path(project); config = load_config(project/'config.yaml'); root = project/'expert'
    if root.exists(): raise ValueError('Preserve previous collection')
    root.mkdir(); teacher = teacher_for(config); accepted = []; attempts = []; seen = reserved(config)
    def admit(row, data, split):
        row['split'] = split
        if row.get('options'):
            key = pose_key(row['options'])
            if key in seen: row.update(accepted=False, error='Reserved/duplicate start excluded')
            seen.add(key)
        if row['accepted']:
            file = root/'trajectories'/f'{len(accepted):04d}.json'
            write_json(file, dict(initial=row['initial'], states=data['states'], actions=data['actions'].tolist()))
            accepted.append((row, data))
        attempts.append(row)
        write_json(root/'collection_progress.json', dict(attempts=attempts, accepted=len(accepted)))
        print(json.dumps({k: row.get(k) for k in ('target_id', 'scope', 'split', 'accepted', 'reason', 'error')}), flush=True)
    try:
        for target, indices in [('bay_26', [1, 3]), ('bay_29', [3, 4])]:
            for split, fraction in [('train', 0.), ('dev', .5)]:
                for n in range(per_split):
                    if (project/'STOP').exists(): raise InterruptedError('Expert experiment stopped')
                    dx = .035 + .012*(n % 7 - 3 + fraction)
                    dy = .008*(n // 7 - 1 + fraction)
                    angle = .004*(n % 3 - 1 + fraction)
                    index = indices[n % len(indices)]
                    options = warm_start(config, teacher, target, index, dx, dy, angle)
                    row, data = execute(config, teacher, options, 20261117000 + len(attempts), index=index)
                    row.update(collection_origin='guarded_parallel_full_expert', reference_start_index=index)
                    admit(row, data, split)
        # Existing partial starts remain unchanged; unsuccessful searches are
        # recorded rather than declaring the bays impossible or relaxing them.
        for target in ('bay_23', 'bay_26', 'bay_29', 'bay_32'):
            for split, offset in [('train', 0), ('dev', 11)]:
                candidates = [r for r in config['direct_ppo']['training_starts'] if
                    config['layout']['bays'][r['bay_index']]['id'] == target and r['start_kind'] == 'parallel_finish']
                for n in range(2):
                    options = copy.deepcopy(candidates[(n + offset) % len(candidates)])
                    options['state']['x'] += .003*(1 if split == 'train' else -1)
                    options['randomize_guard'] = True
                    row, data = execute(config, teacher, options, 20261117000 + len(attempts), search=True, timeout=5.)
                    row['collection_origin'] = 'existing_parallel_finish_search'
                    admit(row, data, split)
    finally:
        teacher.close()
    desc = write_dataset(root, config, accepted, attempts)
    desc.update(expert='Guarded parallel-only physically executed trajectories',
                whole_maneuver_coverage=validate_labels(config, desc), reset_bank_unchanged=True)
    write_json(root/'dataset.json', desc)
    return desc


def fit(project, source=None, dataset=None, output='bc', epochs=160):
    project = Path(project); config = load_config(project/'config.yaml')
    source = Path(source or project/'reference/model'); dataset = Path(dataset or project/'expert')
    root = project/output
    if root.exists(): raise ValueError('Preserve previous fit')
    root.mkdir(); desc = json.loads((dataset/'dataset.json').read_text()); coverage = validate_labels(config, desc)
    if desc['preprocessing'] != fingerprint(config): raise ValueError('Existing observation/action contract differs')
    model, norm = load_policy(source, config); torch.manual_seed(20261117); rng = np.random.default_rng(20261117)
    if not isinstance(model.policy, ParallelResidualPolicy): install(model, config, norm)
    policy = model.policy; original = {k: v.clone() for k, v in policy.state_dict().items() if not k.startswith('parallel_')}
    flags = {name: p.requires_grad for name, p in policy.named_parameters()}
    for name, p in policy.named_parameters(): p.requires_grad_(name.startswith('parallel_head.'))
    optimizer = torch.optim.Adam(policy.parallel_head.parameters(), lr=3e-4)
    data = {}
    try:
        for split in ('train', 'dev'):
            path = dataset/(split+'.npz')
            if hashlib.sha256(path.read_bytes()).hexdigest() != desc['splits'][split]['sha256']:
                raise ValueError('Verified label file changed')
            with np.load(path) as z:
                raw = z['observations']; actions = z['actions']; weights = z['sampling_weights']
            from .action_codec import decode
            decode(config, actions)
            x = torch.as_tensor(norm.normalize_obs(raw.copy()) if norm else raw, device=model.device)
            if not policy.parallel_mask(x).all(): raise ValueError('An ordinary observation entered parallel BC')
            data[split] = (x, torch.as_tensor(actions, dtype=torch.long, device=model.device),
                           torch.as_tensor(weights/weights.mean(), dtype=torch.float32, device=model.device))
        def loss(split, indices=None):
            x, y, w = data[split]
            if indices is not None: x, y, w = x[indices], y[indices], w[indices]
            heads = policy.get_distribution(x).distribution
            return ((-heads[0].log_prob(y[:, 0]) - 2*heads[1].log_prob(y[:, 1]))/3*w).mean()
        with torch.no_grad(): initial = float(loss('dev'))
        best = initial; state = copy.deepcopy(policy.parallel_head.state_dict()); best_epoch = 0; history = []
        for epoch in range(1, epochs + 1):
            if (project/'STOP').exists(): raise InterruptedError('Parallel fit stopped')
            for indices in np.array_split(rng.permutation(len(data['train'][0])), max(1, math.ceil(len(data['train'][0])/256))):
                value = loss('train', indices); optimizer.zero_grad(); value.backward()
                torch.nn.utils.clip_grad_norm_(policy.parallel_head.parameters(), .5); optimizer.step()
            with torch.no_grad(): train_loss, dev_loss = float(loss('train')), float(loss('dev'))
            history.append(dict(epoch=epoch, train_loss=train_loss, dev_loss=dev_loss))
            if dev_loss < best: best = dev_loss; state = copy.deepcopy(policy.parallel_head.state_dict()); best_epoch = epoch
            if epoch - best_epoch >= 20: break
        policy.parallel_head.load_state_dict(state)
        for name, value in original.items():
            if not torch.equal(value, policy.state_dict()[name]): raise RuntimeError('Original actor/critic changed during parallel BC')
        for name, p in policy.named_parameters():
            p.requires_grad_(flags[name]); p.grad = None
            if name.startswith('parallel_head.'): policy.optimizer.state.pop(p, None)
        save_bundle(model, config, root/'model', norm)
        result = dict(initial_dev_loss=initial, best_dev_loss=best, best_epoch=best_epoch, history=history,
            original_actor_and_critic_exactly_preserved=True, ordinary_correction_exactly_zero=True,
            inherited_environment_steps=model.num_timesteps, supervised_updates_not_environment_steps=True,
            whole_maneuver_coverage=coverage, ppo_settings_unchanged=True, vehicle_commands_sent=False)
        write_json(root/'fit_report.json', result); return result
    finally:
        if norm: norm.close()


def nearest_reference(env, teacher):
    """Select a remaining archived segment from the actually visited pose."""
    local = (env.state.pose()[:2] - env.goal[:2]) @ rotation(env.goal[2])
    pose = np.r_[local[0], -local[1], -wrap(env.state.yaw - env.goal[2])]
    template = PlannedParallelReference(env.c, teacher.plan); best = (float('inf'), 0)
    previous = np.array(teacher.plan['initial'], float)
    for index, item in enumerate(template.segments[1:], 1):
        for fraction in np.linspace(0., 1., max(3, math.ceil(item['distance']/.1))):
            point = ParallelPlanner.advance(previous, item['direction']*item['distance']*fraction, item['curvature'])
            cost = float(np.linalg.norm(point[:2] - pose[:2])) + 2*abs(wrap(point[2] - pose[2]))
            if cost < best[0]: best = (cost, index)
        previous = np.array(item['pose'], float)
    return best


def dagger(project, limit=16, source_model='bc/model', source_dataset='expert', output='dagger',
           query_steps=(2, 9, 19), rollout_steps=30, goal_docking=False):
    project = Path(project); config = load_config(project/'config.yaml'); source = project/source_dataset
    root = project/output
    if root.exists(): raise ValueError('Preserve previous recovery collection')
    root.mkdir(); desc = json.loads((source/'dataset.json').read_text()); validate_labels(config, desc)
    teacher = teacher_for(config); learner, norm = load_policy(project/source_model, config)
    env = GeneralizationParkingEnv(config); queries = []; additions = []; learner_steps = 0
    forbidden = reserved(config) | {pose_key(r['options']) for r in desc['episodes'] if r['split'] == 'dev'}
    recipes = [r for r in desc['episodes'] if r['split'] == 'train' and r['scope'] == 'whole_maneuver'
               and r.get('collection_origin') == 'guarded_parallel_full_expert']
    # Round robin, so recovery coverage is not accidentally one target only.
    pools = {}
    for row in recipes: pools.setdefault(row['target_id'], []).append(row)
    recipes = [pools[target][index] for index in range(max(map(len, pools.values()), default=0))
               for target in sorted(pools) if index < len(pools[target])]
    try:
        for recipe in recipes:
            if len(queries) >= limit: break
            obs, _ = env.reset(seed=recipe['seed'] + 100000, options=recipe['options'])
            for step in range(rollout_steps):
                action, _ = learner.predict(norm.normalize_obs(obs.copy()) if norm else obs, deterministic=True)
                obs, _, term, trunc, _ = env.step(action); learner_steps += 1
                if term or trunc: break
                if step not in query_steps: continue
                if (project/'STOP').exists(): raise InterruptedError('Recovery experiment stopped')
                options = dict(stage=3, bay_index=recipe['options']['bay_index'],
                    start_kind='parallel_dagger_student_state', state=env.state.to_dict())
                if pose_key(options) in forbidden: continue
                snapshot = exact_snapshot(env); file = root/'snapshots'/f'{len(queries):03d}.pkl'
                file.parent.mkdir(exist_ok=True); file.write_bytes(pickle.dumps(snapshot))
                distance, index = nearest_reference(env, teacher)
                row, data = execute(config, teacher, options, recipe['seed'] + 200000,
                    index=index, snapshot=snapshot, search=distance > .6, timeout=8., goal_docking=goal_docking)
                row.update(split='train', collection_origin='dagger_exact_student_state',
                    queried_student_state=env.state.to_dict(), student_step=step+1,
                    snapshot=str(file), snapshot_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                    reference_distance=distance, reference_start_index=index)
                queries.append(row)
                if row['accepted']: additions.append((row, data))
                write_json(root/'queries.json', dict(queries=queries, accepted=len(additions), learner_steps=learner_steps,
                    actual_velocity_steering_gear_and_guards_preserved=True, vehicle_commands_sent=False))
                print(json.dumps(dict(stage='dagger', target=row.get('target_id'), accepted=row['accepted'],
                                      reason=row.get('reason'), error=row.get('error'))), flush=True)
                if len(queries) >= limit: break
    finally:
        env.close(); teacher.close()
        if norm: norm.close()
    combined = list(additions)
    for split in ('train', 'dev'):
        with np.load(source/(split+'.npz')) as arrays:
            for row in desc['episodes']:
                if row['split'] != split: continue
                mask = arrays['episode_ids'] == row['npz_episode_id']
                combined.append((copy.deepcopy(row), {k: arrays[k][mask].copy() for k in ('observations', 'actions', 'rewards')}))
    result = write_dataset(root, config, combined, queries)
    result.update(expert='Parallel-only exact-state recovery and original verified demonstrations',
        accepted_recoveries=len(additions), student_environment_steps=learner_steps,
        whole_maneuver_coverage=validate_labels(config, result))
    write_json(root/'dataset.json', result)
    return result


def compare(reference, candidate):
    """Require full parking improvement and protect every ordinary target."""
    before, after = reference['task_groups'], candidate['task_groups']
    improve = after['parallel_full']['clean_success_rate'] > before['parallel_full']['clean_success_rate']
    no_parallel_regression = all(after[g]['clean_success_rate'] >= before[g]['clean_success_rate']
        for g in ('parallel_entry', 'parallel_finish'))
    protected = [target for target in reference['targets'] if target not in ('bay_23', 'bay_26', 'bay_29', 'bay_32')]
    ordinary = all(candidate['targets'][t]['clean_success_rate'] >= reference['targets'][t]['clean_success_rate']
                   for t in protected)
    collision = candidate['aggregate']['collision_rate'] <= reference['aggregate']['collision_rate']
    return dict(passed=bool(improve and no_parallel_regression and ordinary and collision),
        full_parallel_improved=improve, entry_and_finish_not_worse=no_parallel_regression,
        ordinary_per_target_not_worse=ordinary, collision_not_worse=collision)


def evaluate_candidate(project, bundle, label):
    from .parallel_evaluation import evaluate_bundle
    project = Path(project); config = load_config(project/'config.yaml')
    manifests = [('common', config['auto_training']['profiles'][0]['validation']),
                 ('ordinary_retention', config['auto_training']['retention_manifests'][0])]
    results = {}
    for kind, path in manifests:
        cases = json.loads(Path(path).read_text())['cases']
        result = evaluate_bundle(bundle, config, cases, workers=config['training']['evaluation_workers'],
            deterministic=config['training']['eval_deterministic'], env_factory=GeneralizationParkingEnv,
            progress_file=project/'comparison'/f'{label}_evaluation_progress.json')
        write_json(project/'comparison'/f'{label}_{kind}.json', result); results[kind] = result
    before = json.loads((project/'reference/common.json').read_text())
    gate = compare(before, results['common'])
    retained = json.loads((project/'reference/ordinary_retention.json').read_text())
    gate['ordinary_retention_not_worse'] = all(results['ordinary_retention']['targets'][t]['clean_success_rate'] >= v['clean_success_rate']
        for t, v in retained['targets'].items())
    gate['passed'] = bool(gate['passed'] and gate['ordinary_retention_not_worse'])
    write_json(project/'comparison'/f'{label}_gate.json', gate)
    return gate


def isolate_bundle(project, source, output):
    """Preserve learned parallel behavior without accepting ordinary drift."""
    project = Path(project); config = load_config(project/'config.yaml'); root = project/output
    if root.exists(): raise ValueError('Preserve previous isolated model')
    model, norm = load_policy(source, config)
    reference, reference_norm = load_policy(project/'reference/model', config)
    try:
        if bool(norm) != bool(reference_norm): raise ValueError('Normalization mode differs')
        if norm is not None:
            if norm.obs_rms.count != reference_norm.obs_rms.count: raise ValueError('Frozen normalization count differs')
            np.testing.assert_array_equal(norm.obs_rms.mean, reference_norm.obs_rms.mean)
            np.testing.assert_array_equal(norm.obs_rms.var, reference_norm.obs_rms.var)
        isolate(model, reference)
        for name, value in reference.policy.state_dict().items():
            if not name.startswith('parallel_'):
                torch.testing.assert_close(value, model.policy.state_dict()[name], rtol=0., atol=0.)
        save_bundle(model, config, root/'model', norm)
        write_json(root/'isolation_audit.json', dict(source_parallel_model=str(source),
            original_actor_and_critic_exactly_restored=True, frozen_normalization_preserved=True,
            independent_parallel_actor_and_critic=True, ppo_settings_unchanged=True, vehicle_commands_sent=False))
        return root/'model'
    finally:
        if norm: norm.close()
        if reference_norm: reference_norm.close()


def experiment(project):
    """Run an isolated candidate; running primary learner/config stay untouched."""
    project = Path(project); config = load_config(project/'config.yaml')
    journal = dict(pid=os.getpid(), started_at=time.time(), vehicle_commands_sent=False,
                   main_training_unchanged=True, stages=[])
    def phase(stage, **extra):
        journal.update(stage=stage, updated_at=time.time(), **extra)
        write_json(project/'refinement_status.json', journal)
    try:
        phase('parallel_bc')
        result = fit(project); journal['stages'].append(dict(stage='bc', best_dev_loss=result['best_dev_loss']))
        phase('exact_state_recovery')
        recovery = dagger(project); journal['stages'].append(dict(stage='dagger', accepted=recovery['accepted_recoveries']))
        if recovery['accepted_recoveries'] < 1: raise RuntimeError('No verified recovery labels; do not claim DAgger improvement')
        phase('parallel_recovery_bc')
        fit(project, source=project/'bc/model', dataset=project/'dagger', output='dagger_bc')
        phase('ppo_continuation')
        from .learning import train, TrainingSession
        c = copy.deepcopy(config); c['training']['stop_file'] = str(project/'STOP')
        session = TrainingSession(); bundle = project/'dagger_bc/model'
        try:
            # A bounded separate comparison budget; the active learner remains
            # unlimited. No training hyperparameter or reset bank is rewritten.
            for number in range(1, 11):
                if (project/'STOP').exists(): raise InterruptedError('Parallel experiment stopped')
                out = project/'ppo'/f'round_{number:03d}'
                train(c, out, config['auto_training']['steps_per_round'],
                    config['auto_training']['profiles'][0]['validation'], bundle,
                    env_factory=GeneralizationParkingEnv, session=session)
                bundle = out/'final'
                phase('ppo_continuation', pilot_round=number, candidate=str(bundle))
                from .auto_train import evaluation_kind, quick_cases
                if evaluation_kind(number, config['auto_training']) == 'quick':
                    from .parallel_evaluation import evaluate_bundle
                    all_cases = json.loads(Path(config['auto_training']['profiles'][0]['validation']).read_text())['cases']
                    cases = quick_cases(all_cases, config['auto_training']['quick_evaluation_cases'])
                    with session.evaluation_guard(project/'ppo/evaluation_continuity.json'):
                        diagnostic = evaluate_bundle(bundle, config, cases, workers=config['training']['evaluation_workers'],
                            deterministic=config['training']['eval_deterministic'], env_factory=GeneralizationParkingEnv,
                            progress_file=project/'evaluation_progress.json')
                    diagnostic.update(diagnostic_only=True, used_for_model_selection=False)
                    write_json(out/'quick_validation.json', diagnostic)
        finally:
            session.close()
        phase('isolate_parallel_actor_and_critic')
        bundle = isolate_bundle(project, bundle, 'isolated_ppo')
        phase('common_comparison', candidate=str(bundle))
        gate = evaluate_candidate(project, bundle, 'isolated_ppo')
        if not gate['passed']:
            phase('pre_ppo_comparison')
            bundle = isolate_bundle(project, project/'dagger_bc/model', 'isolated_bc')
            gate = evaluate_candidate(project, bundle, 'isolated_bc')
        if gate['passed']:
            phase('held_out_comparison', candidate=str(bundle))
            from .parallel_evaluation import evaluate_bundle
            cases = json.loads(Path(config['auto_training']['profiles'][0]['held_out']).read_text())['cases']
            before = evaluate_bundle(project/'reference/model', config, cases, workers=config['training']['evaluation_workers'],
                deterministic=True, env_factory=GeneralizationParkingEnv, progress_file=project/'evaluation_progress.json')
            after = evaluate_bundle(bundle, config, cases, workers=config['training']['evaluation_workers'],
                deterministic=True, env_factory=GeneralizationParkingEnv, progress_file=project/'evaluation_progress.json')
            write_json(project/'comparison/reference_held_out.json', before); write_json(project/'comparison/candidate_held_out.json', after)
            held = compare(before, after); gate['held_out'] = held; gate['passed'] = bool(gate['passed'] and held['passed'])
        write_json(project/'comparison/final_gate.json', dict(gate, candidate=str(bundle),
            deployment_changed=False, vehicle_commands_sent=False))
        phase('candidate_verified' if gate['passed'] else 'not_accepted', candidate=str(bundle), acceptance=gate,
              reason='Complete comparison; active learner was not replaced')
    except Exception as error:
        import traceback
        phase('failed', error=str(error)); (project/'experiment_error.txt').write_text(traceback.format_exc()); raise


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('mode', choices=['collect', 'fit', 'run'])
    p.add_argument('--project', required=True); p.add_argument('--per-split', type=int, default=16)
    p.add_argument('--epochs', type=int, default=160); args = p.parse_args()
    if args.mode == 'collect': collect(args.project, args.per_split)
    elif args.mode == 'fit': fit(args.project, epochs=args.epochs)
    else: experiment(args.project)


if __name__ == '__main__': main()
