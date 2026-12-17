"""Fit optional training workspaces from train-only verified demonstrations."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import yaml
from .env import load_config
from .geometry import rotation
from .learning import fingerprint
from .maneuver_limits import SCHEMA, validate_limits
from .model import State, footprint


def family(bay):
    return 'parallel' if bay.get('parking_style') == 'parallel' else 'ordinary'


def body_from_observation(obs, vehicle):
    if np.any(np.abs(obs[:2]) >= .999999):
        raise ValueError('Clipped demonstration pose cannot fit a workspace')
    difference = math.atan2(float(obs[2]), float(obs[3]))
    xy = -(np.asarray(obs[:2], float)*12.)@rotation(difference)
    return footprint(State(float(xy[0]), float(xy[1]), -difference), vehicle)


def build(config_path, datasets, output):
    root = Path(output).resolve()
    if root.exists():
        raise ValueError('Preserve previous projects: choose a new output')
    c = copy.deepcopy(load_config(config_path))
    bays = {b['id']:b for b in c['layout']['bays']}
    bodies = {}; sources = []; episodes = 0
    for directory in map(Path, datasets):
        description = json.loads((directory/'dataset.json').read_text())
        if description['preprocessing'] != fingerprint(c):
            raise ValueError('Workspace demonstration contract differs')
        path = directory/'train.npz'
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != description['splits']['train']['sha256']:
            raise ValueError('Workspace demonstration hash mismatch')
        sources.append(dict(dataset=str(directory.resolve()),split='train',sha256=sha))
        with np.load(path) as data:
            for row in description['episodes']:
                if row['split'] != 'train':
                    continue
                result = row.get('result', row)
                if not row.get('accepted') or result.get('reason') != 'success' or result.get('line_crossings') != 0:
                    raise ValueError('Workspace requires verified clean successful episodes')
                target = row.get('target', result.get('target_id'))
                mask = data['episode_ids'] == row['npz_episode_id']
                if not mask.any():
                    raise ValueError('Workspace episode has no stored actions')
                points = [body_from_observation(obs,c['vehicle']) for obs in data['observations'][mask]]
                bodies.setdefault(target,[]).extend(points)
                episodes += 1
    if not bodies:
        raise ValueError('No training demonstrations for maneuver workspaces')
    final = footprint(State(),c['vehicle'])
    family_bodies = {}
    for key,points in bodies.items():
        family_bodies.setdefault(family(bays[key]),[]).extend(points)
    bounds = {}; provenance = {}
    for key,bay in bays.items():
        # A family fallback is deliberately broader than a single observed bay.
        # It avoids inventing a tight limit for bays without a successful demo.
        points = bodies.get(key, family_bodies.get(family(bay)))
        if points is None:
            raise ValueError('Missing demonstrated maneuver family: '+family(bay))
        q = np.concatenate([*points,final])
        bounds[key] = [float(q[:,0].min()),float(q[:,0].max()),
                       float(q[:,1].min()),float(q[:,1].max())]
        provenance[key] = 'target_train' if key in bodies else family(bay)+'_train_fallback'
    c['training_maneuver_limits'] = dict(schema=SCHEMA,bounds_by_target=bounds,
        margin_m=.75,start_margin_m=1.5,penalty_grace_s=1.,outside_timeout_s=4.,
        no_progress_s=4.,position_progress_m=.1,angle_progress_rad=math.radians(5.),
        away_tolerance_m=.25,penalty_per_m_s=-1.,
        termination_penalty=float(c['reward']['out_of_bounds']))
    c['maneuver_limits_provenance'] = dict(sources=sources,train_episodes=episodes,
        bounds_sources=provenance,frame='target rear axle: x longitudinal, y lateral; metres',
        validation_or_heldout_used_for_fitting=False,vehicle_commands=False,
        physical_map_checks_unchanged=True,offline_training_only=True)
    validate_limits(c)
    root.mkdir(parents=True)
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    (root/'workspace_fit.json').write_text(json.dumps(c['maneuver_limits_provenance'],indent=2)+'\n')
    return c


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--datasets',nargs='+',required=True)
    p.add_argument('--output',required=True)
    a=p.parse_args();c=build(a.config,a.datasets,a.output)
    print(json.dumps(c['maneuver_limits_provenance'],indent=2))


if __name__ == '__main__':
    main()
