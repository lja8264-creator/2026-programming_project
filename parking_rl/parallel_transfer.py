"""Offline transfer of a preserved parallel expert into categorical PPO data.

The historical expert is path control plus a learned residual. It is never
described as a standalone parking policy. Adapted commands must succeed through
the recipient's real Gym dynamics/geometry before they become demonstrations.
"""
import copy
import json
import math
import hashlib
from pathlib import Path
import numpy as np

from .action_codec import encode
from .env import ParkingEnv, load_config
from .geometry import rotation, wrap, box, intersects
from .model import footprint
from .parallel_tracking import load_policy as load_parallel, canonical_pose, path_errors
from .providers import observation_contract
from .response_reference import ResponseReference, reference_observation


def mirrored_reference_observation(observation, side):
    if side not in (-1, 1):
        raise ValueError('Reference side must be -1 or 1')
    result = np.asarray(observation, float).copy()
    result[[1, 2, 7]] *= side
    return result


def quantized_command(config, command, cap):
    applied = encode(config, command)
    bins = np.asarray(config['simulation']['action_encoding']['speed'])
    physical = bins * cap
    requested = command[1] * cap
    band = config['vehicle'].get('speed_deadband_mps', 0.)
    if abs(requested) > band and abs(physical[applied[1]]) <= band:
        eligible = np.flatnonzero((np.sign(physical) == np.sign(requested)) & (np.abs(physical) > band))
        if len(eligible):
            applied[1] = eligible[np.argmin(np.abs(physical[eligible] - requested))]
    return applied


class ParallelExpert:
    def __init__(self, bundle, recipient):
        self.bundle = Path(bundle)
        self.source = load_config(self.bundle / 'config.yaml')
        self.model, self.norm = load_parallel(self.bundle, self.source)
        self.plan = json.loads(Path(self.source['path_tracking']['plan']).read_text())
        self.config = recipient
        for name in ('wheelbase', 'front', 'rear', 'width', 'max_steer', 'max_speed'):
            if not math.isclose(self.source['vehicle'][name], recipient['vehicle'][name], rel_tol=1e-9):
                raise ValueError('Teacher/recipient physical geometry differs: ' + name)
        source_names = observation_contract(self.source)[1]
        names = observation_contract(recipient)[1]
        self.indices = [names.index(name) for name in source_names]
        self.controller = None
        self.residual_changes = 0

    def reset(self, env, side=1, speed=.35, start_index=0):
        self.side = side
        self.controller = ResponseReference(env.c, self.plan,
            speed=speed, decision_dt=env.sim['dt'],
            feedback={'stop_hold_s': .5, 'heading_gain': 0.,
                      'cross_track_gain': 0., 'progress_mode': 'heading'})
        self.residual_changes = 0
        if not 0 <= start_index < len(self.controller.segments):
            raise ValueError('Invalid inherited reference stage')
        self.controller.index = start_index

    def predict(self, env, observation):
        raw = np.asarray(observation)[self.indices]
        # Accurate observed geometry is used for the supplied reference; the
        # original neural input scaling and normalization remain unchanged.
        path_obs = mirrored_reference_observation(reference_observation(env.estimate, raw), self.side)
        reference = self.controller.predict(path_obs)[0].copy()
        reference[0] *= self.side
        if self.controller.index >= len(self.controller.segments):
            reference = np.array([0., -.12/env.c['max_speed'] if env.state.gear == 1 else 0.], np.float32)
        index = min(self.controller.index, len(self.controller.segments) - 1)
        item = self.controller.segments[index]
        phase = self.controller.phase if self.controller.index < len(self.controller.segments) else 'done'
        pose = canonical_pose(raw, self.side)
        target = np.asarray(item['pose'])
        local = (target[:2] - pose[:2]) @ rotation(pose[2])
        remaining, cross, angle = path_errors(pose, item)
        maximum = math.tan(env.c['max_steer']) / env.c['wheelbase']
        extra = [local[0]/12, local[1]/12, math.sin(angle), math.cos(angle),
                 remaining/12, cross/3, item['curvature']/maximum, item['direction'],
                 *[float(phase == p) for p in ('steer', 'drive', 'brake', 'done')],
                 *reference, self.controller.index/len(self.controller.segments)]
        teacher_obs = np.r_[raw, np.clip(extra, -1, 1)].astype(np.float32)
        residual = self.model.predict(self.norm.normalize_obs(teacher_obs.copy()), deterministic=True)[0]
        actual = reference.astype(float).copy()
        if phase == 'drive' and abs(actual[1] * env.c['max_speed']) > .01:
            settings = self.source['path_tracking']
            actual[0] += self.side * settings['max_steer_residual_rad'] * residual[0] / env.c['max_steer']
            direction = item['direction']
            magnitude = abs(actual[1] * env.c['max_speed']) + settings['max_speed_residual_mps'] * residual[1]
            actual[1] = direction * max(0., min(abs(reference[1]*env.c['max_speed']), magnitude)) / env.c['max_speed']
        # The new speed envelope also depends on the requested wheel angle.
        # Quantize steering first so labels use the same cap as env.step().
        steer_index=encode(env.config,[float(np.clip(actual[0],-1,1)),0.])[0]
        steer_bin=env.config['simulation']['action_encoding']['steering'][steer_index]
        cap=env.command_speed_cap(steer_bin*env.c['max_steer'])
        actual[1] *= env.c['max_speed'] / cap
        actual = np.clip(actual, -1, 1).astype(np.float32)
        baseline = reference.copy()
        baseline[1] *= env.c['max_speed'] / env.command_speed_cap()
        # Preserve an expert creep request instead of rounding it into the
        # recipient actuator's deadband. The resulting motion is replayed.
        applied = quantized_command(env.config, actual, cap)
        self.residual_changes += not np.array_equal(applied, encode(env.config, np.clip(baseline, -1, 1)))
        return applied

    def close(self):
        if self.norm is not None:
            self.norm.close()


def inherited_start(config, target, plan, side, dx=0., dy=0., start_index=0,outside_only=True):
    env = ParkingEnv(config)
    index = next(i for i, bay in enumerate(config['layout']['bays']) if bay['id'] == target)
    try:
        bay = config['layout']['bays'][index]
        offset = (config['vehicle']['front'] - config['vehicle']['rear']) / 2
        goal = np.r_[np.array([bay['x'], bay['y']]) - rotation(bay['yaw']) @ [offset, 0.], bay['yaw']]
        from .parallel_planner import PlannedParallelReference
        template = PlannedParallelReference(config['vehicle'], plan)
        local = np.asarray(plan['initial'] if start_index == 0 else template.segments[start_index-1]['pose'], float).copy()
        local[0] += dx; local[1] = side * (local[1] + dy); local[2] *= side
        xy = goal[:2] + rotation(goal[2]) @ local[:2]
        options = dict(stage=3, bay_index=index, start_kind='near_bay_inherited_parallel',
                       state=dict(x=float(xy[0]), y=float(xy[1]), yaw=wrap(float(goal[2]+local[2])),
                                  speed=0., steer=0., gear=1))
        env.reset(seed=191102, options=options)
        if outside_only and intersects(footprint(env.state, env.c), box(env.bay)):
            raise ValueError('Inherited parallel start must be fully outside the bay')
        if not outside_only:options['training_scope']='partial_final_alignment_not_full_parking'
        return options
    finally:
        env.close()


def extend_legacy_layout(recipient, source):
    """Append disjoint historical synthetic regions; never widen current bays."""
    import shapely
    result = copy.deepcopy(recipient)
    existing = shapely.union_all([shapely.Polygon(p) for p in recipient['layout']['aisle_polygons']] +
                                [shapely.Polygon(b['polygon']) for b in recipient['layout']['bays']])
    legacy = [copy.deepcopy(b) for b in source['layout']['bays'] if b.get('parking_style') == 'parallel']
    ids = {b['id'] for b in legacy}
    if ids & {b['id'] for b in result['layout']['bays']}:
        raise ValueError('Legacy target IDs already exist')
    aisles = []
    for points in source['layout']['aisle_polygons']:
        xy = np.asarray(points)
        if any(np.all(xy[:,0] >= b['episode_bounds'][0]) and np.all(xy[:,0] <= b['episode_bounds'][1]) and
               np.all(xy[:,1] >= b['episode_bounds'][2]) and np.all(xy[:,1] <= b['episode_bounds'][3]) for b in legacy):
            if shapely.Polygon(points).intersects(existing):
                raise ValueError('Legacy synthetic aisle overlaps the current measured layout')
            aisles.append(copy.deepcopy(points))
    if not aisles:
        raise ValueError('No isolated legacy training aisles')
    result['layout']['bays'].extend(legacy)
    result['layout']['aisle_polygons'].extend(aisles)
    result['layout'].setdefault('synthetic_regions', []).extend(copy.deepcopy(source['layout']['synthetic_regions']))
    result['layout']['obstacles'].extend(copy.deepcopy(o) for o in source['layout']['obstacles'] if o.get('region_id') in ids)
    result['parallel_transfer'] = dict(legacy_target_ids=sorted(ids),
        legacy_regions='Historical synthetic training maps; not new MORAI measurements',
        current_bays_unchanged=True, current_vehicle_unchanged=True)
    return result


def replay_expert(expert, config, options, side, speed, seed, start_index=0,feedback=None):
    env = ParkingEnv(config)
    observations = []; actions = []; rewards = []
    try:
        obs, info = env.reset(seed=seed, options=options)
        expert.reset(env, side=side, speed=speed, start_index=start_index)
        if feedback is not None:expert.controller.f.update(feedback)
        for _ in range(math.ceil(env.sim['horizon']/env.sim['dt']) + 2):
            action = expert.predict(env, obs)
            observations.append(obs.copy()); actions.append(action.copy())
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(float(reward))
            if terminated or truncated:
                break
        result = {key: info[key] for key in ('reason','target_id','position_error','angle_error',
                    'elapsed','gear_switches','line_crossings','line_contact_seconds')}
        result.update(side=side, speed=speed, start_index=start_index, decisions=len(actions),
                      residual_changed_categorical_actions=expert.residual_changes)
        return result, np.asarray(observations,np.float32), np.asarray(actions,np.int64), np.asarray(rewards,np.float32)
    finally:
        env.close()


def build_dataset(config_path, teacher_bundle, recipes, output):
    """Keep old examples and add only recipient-physics clean successes."""
    import yaml
    root = Path(output).resolve()
    if root.exists():
        raise ValueError('Preserve datasets: use a new transfer output')
    root.mkdir(parents=True)
    config = load_config(config_path)
    original = Path(config['training']['demonstration_anchor']['dataset'])
    description = json.loads((original/'dataset.json').read_text())
    next_ledger_id = max(row['id'] for row in description['episodes']) + 1
    from .learning import fingerprint
    if description['preprocessing'] != fingerprint(config):
        raise ValueError('Original anchor contract differs')
    expert = ParallelExpert(teacher_bundle, config)
    exclusions = {}
    for profile in config['auto_training']['profiles']:
        for key in ('validation', 'held_out'):
            p = Path(profile[key]); exclusions[str(p.resolve())] = hashlib.sha256(p.read_bytes()).hexdigest()
    source_cases = Path(expert.source['path_tracking']['plan']).with_name('validation.json')
    exclusions[str(source_cases.resolve())] = hashlib.sha256(source_cases.read_bytes()).hexdigest()
    def pose_key(options):
        return tuple(round(float(options['state'][key]), 8) for key in ('x','y','yaw','gear'))
    reserved = {pose_key(case['options']) for path in exclusions
                for case in json.loads(Path(path).read_text())['cases']}
    accepted = []; attempts = []; data = {}
    original_banks = copy.deepcopy(config['direct_ppo']['training_starts'])
    seen = set()
    try:
        for split in ('train','dev'):
            path = original/(split+'.npz')
            if hashlib.sha256(path.read_bytes()).hexdigest() != description['splits'][split]['sha256']:
                raise ValueError('Original arrays changed')
            with np.load(path) as old:
                data[split] = {key:[old[key].copy()] for key in old.files}
        for recipe in recipes:
            for split, offsets in [('train',[-.03,-.02,-.01,0.,.01,.02]),('dev',[-.015,.015])]:
                for ordinal, offset in enumerate(offsets):
                    target = recipe['target_id']; index = recipe.get('start_index',0)
                    try:
                        options = inherited_start(config,target,expert.plan,recipe['side'],
                            dx=recipe['dx']+offset,start_index=index)
                        key = pose_key(options)
                        if key in reserved or key in seen:
                            raise ValueError('Transfer start overlaps a reserved or duplicate pose')
                        seen.add(key)
                        # Retain the original three start classes in the mixed sampler.
                        related = [row for row in original_banks if row['bay_index']==options['bay_index']]
                        xy=np.array([options['state']['x'],options['state']['y']])
                        nearest=min(related,key=lambda row:np.linalg.norm(xy-[row['state']['x'],row['state']['y']]))
                        options['start_kind']=nearest['start_kind']
                        options['knowledge_origin']='legacy_parallel_tracking'
                        result,x,y,rewards=replay_expert(expert,config,options,recipe['side'],recipe['speed'],
                            19310000+len(attempts),start_index=index)
                        row=dict(result)
                        row.update(id=next_ledger_id+len(attempts),split=split,options=options,
                                   accepted=result['reason']=='success' and result['line_crossings']==0,
                                   seed=19310000+len(attempts),
                                   teacher_bundle=str(Path(teacher_bundle).resolve()))
                        if row['accepted']:
                            row['target_id']=target
                            episode_id=int(data[split]['episode_ids'][0].max())+1+sum(a['split']==split for a in accepted)
                            row['npz_episode_id']=episode_id
                            for field,values in [('observations',x),('actions',y),('rewards',rewards),
                                                 ('episode_ids',np.full(len(y),episode_id,np.int64))]:
                                data[split][field].append(values)
                            accepted.append(row)
                    except ValueError as error:
                        row=dict(id=next_ledger_id+len(attempts),split=split,target_id=target,accepted=False,error=str(error))
                    attempts.append(row)
                    (root/'collection_progress.json').write_text(json.dumps(attempts,indent=2)+'\n')
                    print(json.dumps({k:v for k,v in row.items()if k not in ['options','teacher_bundle']}),flush=True)
        if not any(row['split']=='train'for row in accepted)or not any(row['split']=='dev'for row in accepted):
            raise ValueError('No independently verified train/dev transfer successes')
        report=dict(source='Current Gym successes from preserved historical path-plus-residual expert',
            preprocessing=fingerprint(config),original_dataset=str(original.resolve()),
            source_teacher=str(Path(teacher_bundle).resolve()),
            source_teacher_sha256=hashlib.sha256((Path(teacher_bundle)/'model.zip').read_bytes()).hexdigest(),
            current_physics=True,current_layout_unchanged=True,exclusion_manifests=exclusions,
            episodes=copy.deepcopy(description['episodes'])+attempts,splits={})
        report['transferred_episodes']=copy.deepcopy(accepted)
        for split in ('train','dev'):
            arrays={key:np.concatenate(parts)for key,parts in data[split].items()}
            n_original=description['splits'][split]['samples'];n_new=len(arrays['actions'])-n_original
            if n_new<=0:raise ValueError('Missing transfer samples')
            arrays['sampling_weights']=np.r_[np.full(n_original,.5/n_original),np.full(n_new,.5/n_new)]
            arrays['is_transferred']=np.r_[np.zeros(n_original,bool),np.ones(n_new,bool)]
            dest=root/(split+'.npz');np.savez_compressed(dest,**arrays)
            report['splits'][split]=dict(episodes=description['splits'][split]['episodes']+sum(x['split']==split for x in accepted),
                samples=len(arrays['actions']),original_samples=n_original,transferred_samples=n_new,
                targets=sorted(set(description['splits'][split]['targets'])|{x['target_id']for x in accepted if x['split']==split}),
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
        bank=original_banks+[copy.deepcopy(row['options'])for row in accepted if row['split']=='train']
        bank_path=root/'starts.json';bank_path.write_text(json.dumps(dict(starts=bank,original_starts=len(original_banks),
            transfer_starts=len(bank)-len(original_banks),validation_included=False),indent=2)+'\n')
        for profile in config['auto_training']['profiles']:
            profile['start_bank']=str(bank_path)
        config['direct_ppo']['training_starts']=bank
        config['recovery']['previous_dataset']=str(original.resolve())
        config['recovery']['dataset']=str(root)
        anchor=config['training']['demonstration_anchor']
        anchor.update(dataset=str(root),sha256=report['splits']['train']['sha256'],use_sampling_weights=True)
        config['parallel_transfer']=dict(teacher_bundle=report['source_teacher'],
            teacher_sha256=report['source_teacher_sha256'],verified_targets=sorted({x['target_id']for x in accepted}),
            teacher_role='Historical learned residual plus supplied path; offline only',
            inference='Existing categorical PPO only; no legacy reference required at inference')
        (root/'config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
        report['config_sha256']=hashlib.sha256((root/'config.yaml').read_bytes()).hexdigest()
        report['accepted_per_target']={target:sum(x['target_id']==target for x in accepted)for target in sorted({x['target_id']for x in accepted})}
        (root/'dataset.json').write_text(json.dumps(report,indent=2)+'\n')
        return report
    finally:
        expert.close()
