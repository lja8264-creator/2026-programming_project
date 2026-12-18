"""Execute perturbed training trajectories and retain clean parallel entry and correction examples."""
import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from parking_rl.env import load_config
from parking_rl.geometry import box, intersects, rotation, wrap
from parking_rl.model import footprint
from parking_rl.multimap_env import MultiMapParkingEnv
from parking_rl.ordinary_transfer import reference_action
from parking_rl.parallel_refinement import terminal_command
from parking_rl.study_sampling import pose_key


def goal(bay, vehicle):
    offset = (vehicle['front'] - vehicle['rear']) / 2
    return np.array([bay['x'], bay['y']]) - rotation(bay['yaw']) @ [offset, 0.]


def replay(env, options, actions, seed, reserved):
    if pose_key(options) in reserved:
        return None
    try:
        obs, info = env.reset(seed=seed, options=options)
    except ValueError as error:
        if 'invalid/colliding/outside' in str(error):
            return None
        raise
    if env.parking_geometry():
        return None
    outside = not intersects(footprint(env.state, env.c), box(env.bay))
    states, observations, labels, motion, clean_steps = [], [], [], [], []
    for index in range(len(actions) + 30):
        if index < len(actions):
            action = actions[index]
        else:
            command = terminal_command(env)
            if command is None:
                break
            action = reference_action(env, command)
        initial = env.state.to_dict()
        states.append(initial)
        labels.append(action.copy())
        observations.append(obs.copy())
        prior_crossings = env.line_crossings
        obs, _, done, trunc, info = env.step(action)
        clean_steps.append(info['reason'] in ('running', 'success') and
                           env.line_crossings == prior_crossings and not env.line_active and env.estimate.valid)
        delta = np.array([env.state.x-initial['x'], env.state.y-initial['y']])
        travel = np.dot(delta, [np.cos(initial['yaw']), np.sin(initial['yaw'])])
        motion.append((travel, wrap(env.state.yaw-initial['yaw'])))
        if info['line_crossings'] or done or trunc:
            break
    if info['reason'] != 'success' or info['line_crossings']:
        return None
    return dict(states=states, obs=observations, actions=np.asarray(labels), motion=np.asarray(motion),
                outside=outside, final=env.state.to_dict(), target=env.bay['id'], clean_steps=clean_steps)


def maneuver(motion):
    """Find a forward steering segment followed by measured reverse travel."""
    fwd, angle = 0., 0.
    for i, (travel, turn) in enumerate(motion):
        if travel < -.005:
            fwd, angle = 0., 0.
        elif travel > 0:
            fwd += travel
            angle += turn
        if fwd > .08 and abs(angle) > .015:
            reverse = -np.minimum(motion[i+1:, 0], 0.).sum()
            if reverse > .12:
                return dict(forward_m=float(fwd), heading_change_rad=float(angle), reverse_m=float(reverse))
    return None


def collect(root):
    project = Path((root/'project.txt').read_text())
    env = MultiMapParkingEnv(load_config(root/'base.yaml'))
    meta = json.loads((project/'demonstrations/dataset.json').read_text())
    datafile = project/'demonstrations/train.npz'
    if hashlib.sha256(datafile.read_bytes()).hexdigest() != meta['train_sha256']:
        raise ValueError('Training demonstration checksum mismatch')
    with np.load(datafile) as d:
        actions, ids = d['actions'], d['episode_ids']
    rows = [r for r in meta['episodes'] if r.get('merged_split') == 'train' and r.get('accepted')
            and r['options']['start_kind'] == 'parallel_full_outside' and r['map_key'] == 'main']
    reserved = {pose_key(r['options']) for r in meta['episodes'] if 'options' in r}
    for path in project.glob('*stage_*.json'):
        reserved.update(pose_key(r['options']) for r in json.loads(path.read_text()).get('cases', []))
    rng = np.random.default_rng(2026112013)
    rng.shuffle(rows)
    keys = [e['key'] for e in env.entries.values() if e['split'] == 'train']
    main = env._read_map('main')['layout']['bays']
    reports, datasets = [], []
    counts = Counter()

    def retain(result, kind, options, seed, source, metric):
        reports.append(dict(kind=kind, map_key=options['map_key'], target=result['target'], options=options,
                            seed=seed, source_episode=source, final=result['final'], reason='success',
                            line_crossings=0, decisions=len(result['obs']), **metric))
        counts[options['map_key'], kind] += 1
        datasets.append((np.asarray(result['obs'], np.float32), result['actions']))
        reserved.add(pose_key(options))
        print(options['map_key'], kind, len(result['obs']), flush=True)

    for attempt in range(360):
        key = keys[attempt % len(keys)]
        if all(counts[key,k] >= 3 for k in ('entry','correction')):
            continue
        row = rows[(attempt // len(keys)) % len(rows)]
        opts = copy.deepcopy(row['options'])
        index = opts['bay_index']
        env._install_map(key)
        src, dst = main[index], env.config['layout']['bays'][index]
        s = opts['state']
        local = rotation(src['yaw']).T @ (np.array([s['x'],s['y']])-goal(src,env.c))
        mirror = -1 if key != 'main' and local[1] < 0 else 1
        local[1] *= mirror
        local += rng.uniform([-.045,-.012],[.045,.012])
        xy = goal(dst,env.c) + rotation(dst['yaw']) @ local
        s.update(x=float(xy[0]), y=float(xy[1]), yaw=wrap(dst['yaw']+mirror*wrap(s['yaw']-src['yaw'])+rng.uniform(-.003,.003)))
        opts.update(map_key=key, randomize_guard=True)
        source = row['merged_episode_id']
        trace = actions[ids == source].copy()
        if mirror < 0:
            steer = np.array(env.sim['action_encoding']['steering'])
            trace[:,0] = np.abs(steer[None,:]+steer[trace[:,0],None]).argmin(axis=1)
        seed = int(rng.integers(2**31))
        result = replay(env, opts, trace, seed, reserved)
        if not result:
            continue
        metric = maneuver(result['motion'])
        if result['outside'] and metric and counts[key,'entry'] < 3:
            retain(result,'entry',opts,seed,source,metric)
        if counts[key,'correction'] >= 3:
            continue
        states = result['states']
        for i in reversed(range(1,len(states))):
            state = states[i]
            if np.linalg.norm(np.array([state['x'],state['y']])-env.goal[:2]) > 2:
                continue
            if result['motion'][i,0] < .005 or maneuver(result['motion'][i:]) is None:
                continue
            opt = dict(opts, state=dict(state), start_kind='partial_correction')
            opt['state']['x'] += float(rng.uniform(-.012,.012))
            new_seed = int(rng.integers(2**31))
            suffix = replay(env,opt,result['actions'][i:],new_seed,reserved)
            if suffix and (metric := maneuver(suffix['motion'])):
                retain(suffix,'correction',opt,new_seed,source,metric)
                break
    env.close()
    kinds = Counter(r['kind'] for r in reports)
    if min(kinds['entry'],kinds['correction']) < 2:
        raise ValueError(f'Insufficient executed maneuvers: {kinds}')
    maps = {k:{m for (m,t),n in counts.items() if t==k and n} for k in kinds}
    weights = [np.full(len(x),1/(len(kinds)*len(maps[r['kind']])*counts[r['map_key'],r['kind']]*len(x)))
               for (x,_),r in zip(datasets,reports)]
    np.savez_compressed(root/'new_samples.npz', observations=np.concatenate([x for x,_ in datasets]),
                        actions=np.concatenate([a for _,a in datasets]), sampling_weights=np.concatenate(weights))
    (root/'new_episodes.json').write_text(json.dumps(reports, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    collect(parser.parse_args().root.resolve())
