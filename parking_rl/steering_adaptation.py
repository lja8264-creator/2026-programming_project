"""Explicit front-wheel limit migration, preserving learned physical commands.

Keep the original categorical angles and append only the newly available
angles. Transform the two steering observations and their frozen statistics;
copy inherited network weights and Adam moments instead of bypassing schema
checks. New steering outputs start below the corresponding old endpoint.
"""
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from .env import ParkingEnv, load_config
from .learning import TimedPPO, fingerprint, load_policy, save_bundle, write_json


def expanded_config(config, degrees):
    result = copy.deepcopy(config); old = config['vehicle']['max_steer']; new = math.radians(degrees)
    if not math.isfinite(new) or not old < new < 1.4:
        raise ValueError('This migration requires an increased confirmed front-wheel limit')
    spec = config['simulation']['action_encoding']
    if spec['kind'] != 'categorical_commands_v1': raise ValueError('Expected categorical physical commands')
    angles = np.asarray(spec['steering']) * old
    spacing = float(np.median(np.diff(angles)))
    additional = np.r_[np.arange(old+spacing, new-1e-8, spacing), new]
    result['vehicle']['max_steer'] = new
    result['simulation']['action_encoding']['steering'] = (np.sort(np.r_[angles, additional, -additional])/new).tolist()
    return result


def observation_columns(config):
    return [i for i, name in enumerate(fingerprint(config)['names'])
            if name in ('steer/max', 'last_target_steer/max')]


def observations(raw, old, new):
    result = np.array(raw, copy=True)
    result[..., observation_columns(old)] *= old['vehicle']['max_steer'] / new['vehicle']['max_steer']
    return result


def action_mapping(old, new):
    a = np.asarray(old['simulation']['action_encoding']['steering']) * old['vehicle']['max_steer']
    b = np.asarray(new['simulation']['action_encoding']['steering']) * new['vehicle']['max_steer']
    mapping = np.abs(a[:, None]-b).argmin(axis=1)
    if np.max(np.abs(a-b[mapping])) > 1e-10 or len(np.unique(mapping)) != len(a):
        raise ValueError('Migration must retain every inherited physical steering command')
    if old['simulation']['action_encoding']['speed'] != new['simulation']['action_encoding']['speed']:
        raise ValueError('Speed commands must remain unchanged')
    return mapping


def actions(raw, old, new):
    result = np.array(raw, copy=True); result[..., 0] = action_mapping(old, new)[result[..., 0]]
    return result


def migrate_bundle(source, config, output, probes):
    source, output = Path(source), Path(output)
    if output.exists(): raise ValueError('Preserve previous steering bundles')
    old = load_config(source/'config.yaml'); mapping = action_mapping(old, config)
    # All other physical, reward and observation-schema fields stay fixed.
    expected = copy.deepcopy(config); expected['vehicle']['max_steer'] = old['vehicle']['max_steer']
    expected['simulation']['action_encoding']['steering'] = old['simulation']['action_encoding']['steering']
    if fingerprint(expected) != fingerprint(old): raise ValueError('Unrelated observation/action contract changed')
    for key in ('vehicle','simulation','layout','reward','observation','perception','generalization_training',
                'boundary_clearance_training','unproductive_stop_training','training_maneuver_limits'):
        if expected.get(key) != old.get(key): raise ValueError('Unrelated physical/task setting changed: '+key)
    original, old_norm = load_policy(source, old); cfg = config['training']
    base = DummyVecEnv([lambda: ParkingEnv(config) for _ in range(cfg['num_envs'])])
    norm = None
    try:
        if old_norm is not None:
            if not cfg.get('freeze_obs_normalization'): raise ValueError('Keep existing frozen statistics')
            norm = VecNormalize.load(source/'vecnormalize.pkl', base); norm.training = False
            # VecNormalize's pickle retains the old categorical action space.
            # Its replacement VecEnv already has the expanded physical bins.
            norm.action_space = base.action_space
            ratio = old['vehicle']['max_steer'] / config['vehicle']['max_steer']; cols = observation_columns(old)
            norm.obs_rms.mean[cols] *= ratio
            norm.obs_rms.var[cols] = (norm.obs_rms.var[cols]+norm.epsilon)*ratio**2-norm.epsilon
            if np.any(norm.obs_rms.var[cols] < 0): raise ValueError('Unrepresentable transformed normalization variance')
        model = TimedPPO(original.policy_class, norm or base, learning_rate=cfg['learning_rate'],
            n_steps=cfg['n_steps'], batch_size=cfg['batch_size'], n_epochs=cfg['n_epochs'],
            gamma=cfg['gamma'], gae_lambda=cfg['gae_lambda'], ent_coef=cfg['ent_coef'],
            vf_coef=original.vf_coef, max_grad_norm=original.max_grad_norm,
            clip_range=original.clip_range, clip_range_vf=original.clip_range_vf,
            normalize_advantage=original.normalize_advantage, target_kl=original.target_kl,
            use_sde=original.use_sde, sde_sample_freq=original.sde_sample_freq,
            policy_kwargs=copy.deepcopy(original.policy_kwargs), device=cfg['device'], seed=cfg['seed'])
        old_count = len(mapping); new_count = len(config['simulation']['action_encoding']['steering'])
        count_speed = len(config['simulation']['action_encoding']['speed'])
        rows = np.r_[mapping, np.arange(count_speed)+new_count]
        extra = sorted(set(range(new_count))-set(mapping))
        old_angles = np.asarray(old['simulation']['action_encoding']['steering'])*old['vehicle']['max_steer']
        new_angles = np.asarray(config['simulation']['action_encoding']['steering'])*config['vehicle']['max_steer']
        nearest = {i:int(np.abs(old_angles-new_angles[i]).argmin()) for i in extra}
        def expand(value, shape, name, moments=False):
            if value.shape == shape: return value.detach().clone()
            if value.ndim not in (1,2) or value.shape[0] != old_count+count_speed or shape[0] != new_count+count_speed or value.shape[1:] != shape[1:]:
                raise ValueError('Unexpected policy shape change: '+name)
            result = torch.zeros(shape, dtype=value.dtype, device=value.device); result[rows] = value
            if not moments:
                for index, parent in nearest.items():
                    result[index] = value[parent]
                    if name in ('action_net.bias', 'parallel_action_net.bias'): result[index] -= 8.
            return result
        state = model.policy.state_dict()
        for name, value in original.policy.state_dict().items(): state[name] = expand(value, state[name].shape, name)
        model.policy.load_state_dict(state)
        old_parameters = dict(original.policy.named_parameters())
        for name, parameter in model.policy.named_parameters():
            previous = old_parameters[name]; saved = original.policy.optimizer.state.get(previous)
            if saved:
                model.policy.optimizer.state[parameter] = {k:expand(v, parameter.shape, name, True) if torch.is_tensor(v) and v.ndim else copy.deepcopy(v) for k,v in saved.items()}
        for target, previous in zip(model.policy.optimizer.param_groups, original.policy.optimizer.param_groups):
            target.update({k:copy.deepcopy(v) for k,v in previous.items() if k != 'params'})
        model.num_timesteps = original.num_timesteps; model._n_updates = original._n_updates
        model.policy.set_training_mode(False)
        raw = np.asarray(probes, np.float32); changed = observations(raw, old, config)
        x = old_norm.normalize_obs(raw.copy()) if old_norm else raw
        y = norm.normalize_obs(changed.copy()) if norm else changed
        if old_norm is None and len(observation_columns(old)):
            raise ValueError('This warm migration requires the existing frozen normalization')
        np.testing.assert_allclose(x, y, atol=2e-6, rtol=2e-6)
        a = original.predict(x, deterministic=True)[0]; b = model.predict(y, deterministic=True)[0]
        np.testing.assert_array_equal(actions(a, old, config), b)
        with torch.no_grad():
            old_values = original.policy.predict_values(torch.as_tensor(x)).numpy()
            new_values = model.policy.predict_values(torch.as_tensor(y)).numpy()
        np.testing.assert_allclose(old_values, new_values, atol=1e-4, rtol=1e-5)
        save_bundle(model, config, output, norm)
        report = dict(source=str(source.resolve()), source_sha256=hashlib.sha256((source/'model.zip').read_bytes()).hexdigest(),
            old_max_deg=math.degrees(old['vehicle']['max_steer']), new_max_deg=math.degrees(config['vehicle']['max_steer']),
            old_steering_bins=old_count, new_steering_bins=new_count, inherited_indices=mapping.tolist(),
            new_angles_deg=np.degrees(new_angles[extra]).tolist(), probes=len(raw),
            inherited_deterministic_physical_commands_preserved=True, critic_predictions_preserved=True,
            frozen_statistics_transformed=True, optimizer_moments_preserved=True, vehicle_commands_sent=False)
        write_json(output/'steering_migration.json', report); return report
    finally:
        if old_norm is not None: old_norm.close()
        (norm or base).close()


def replay_dataset(source, old, config, output):
    """Re-execute inherited physical actions; never just relabel old successes."""
    import pickle
    from .generalization_env import GeneralizationParkingEnv
    from .hybrid_expert import write_dataset
    from .angled_maneuver_demos import correction_evidence
    source, output = Path(source), Path(output)
    if output.exists(): raise ValueError('Preserve previous steering datasets')
    output.mkdir(parents=True); desc = json.loads((source/'dataset.json').read_text())
    if desc['preprocessing'] != fingerprint(old): raise ValueError('Source label schema differs')
    arrays = {}
    for split in ('train','dev'):
        path = source/(split+'.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest() != desc['splits'][split]['sha256']:
            raise ValueError('Source label hash differs')
        with np.load(path) as data: arrays[split] = {k:data[k].copy() for k in data.files}
    env = GeneralizationParkingEnv(config); accepted = []; attempts = []
    try:
        for original in desc['episodes']:
            row = copy.deepcopy(original); split = row['split']; data = arrays[split]
            selected = data['episode_ids'] == row['npz_episode_id']
            commands = actions(data['actions'][selected], old, config)
            observations_out, rewards, states, used = [], [], [], []
            try:
                options = copy.deepcopy(row['options'])
                if row.get('snapshot') and options['state']['gear'] == 0: options['state']['gear'] = 1
                obs, info = env.reset(seed=row['seed'], options=options)
                migrated_snapshot = None
                if row.get('snapshot'):
                    path = Path(row['snapshot'])
                    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                    if row.get('snapshot_sha256') is not None and source_hash != row['snapshot_sha256']:
                        raise ValueError('Source recovery snapshot hash differs')
                    snapshot = pickle.loads(path.read_bytes())
                    for key,value in snapshot['values'].items(): setattr(env,key,copy.deepcopy(value))
                    env.last_action[0] *= old['vehicle']['max_steer']/config['vehicle']['max_steer']
                    env.actuator.base.c = env.c
                    env.done = False; env.estimate = env.provider.read(env); obs = env.observation()
                    np.testing.assert_allclose(obs, observations(snapshot['observation'], old, config), atol=3e-7, rtol=3e-7)
                    from .parallel_refinement import exact_snapshot
                    migrated_snapshot = exact_snapshot(env)
                    row.update(source_snapshot=str(path),source_snapshot_sha256=source_hash)
                initial = env.state.to_dict(); done = truncated = False
                # Small roundoff differences can require an additional terminal
                # stopped hold; no new trajectory or relaxed success predicate.
                for command in [*commands, *([commands[-1]]*3)]:
                    observations_out.append(obs.copy()); used.append(command.copy())
                    obs, reward, done, truncated, info = env.step(command)
                    rewards.append(reward); states.append(info['state'])
                    if done or truncated: break
                row.update({k:info[k] for k in ('reason','position_error','angle_error','elapsed','line_crossings','gear_switches')})
                row.update(accepted=bool(done and info['reason']=='success' and info['line_crossings']==0),
                    initial=initial, decisions=len(used), steering_reexecuted=True,
                    source_dataset=str(source), planner_only_success=False, vehicle_commands_sent=False)
                if row['target_id'].startswith('angled_'):
                    corrected, phases = correction_evidence(initial, states, env.goal)
                    row.update(corrective_motion_verified=corrected, motion_phases=phases)
                    row['accepted'] = row['accepted'] and corrected
                if row['accepted']:
                    if migrated_snapshot is not None:
                        path = output/'snapshots'/f'{len(accepted):03d}.pkl'; path.parent.mkdir(exist_ok=True)
                        path.write_bytes(pickle.dumps(migrated_snapshot))
                        row.update(snapshot=str(path.resolve()),snapshot_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                    accepted.append((row, dict(observations=np.asarray(observations_out,np.float32),
                        actions=np.asarray(used,np.int64), rewards=np.asarray(rewards,np.float32))))
            except (ValueError, AssertionError, RuntimeError) as error:
                row.update(accepted=False,error=str(error))
            attempts.append(row)
            write_json(output/'reexecution_progress.json',dict(attempts=len(attempts),accepted=len(accepted),latest={k:row.get(k)for k in ('target_id','reason','accepted','error')},rows=attempts))
        result = write_dataset(output,config,accepted,attempts)
        result.update(expert='Inherited physical commands re-executed after front-wheel limit migration',
            source_dataset=str(source),steering_reexecuted=True,
            covered_targets=sorted({r['target_id']for r,_ in accepted}))
        write_json(output/'dataset.json',result); return result
    finally: env.close()
