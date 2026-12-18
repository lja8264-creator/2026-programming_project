"""Independently replay archived actions, with no reference controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
from parking_rl.env import ParkingEnv, load_config


def verify(job):
    config, row, observations, actions, rewards = job
    env = ParkingEnv(config)
    try:
        obs, info = env.reset(seed=row['seed'], options=row['options'])
        observation_error = reward_error = 0.
        done = False
        for i, action in enumerate(actions):
            if done:
                raise ValueError('Stored actions continue after termination')
            observation_error = max(observation_error, float(np.max(np.abs(obs-observations[i]))))
            obs, reward, term, trunc, info = env.step(action)
            reward_error = max(reward_error, abs(reward-float(rewards[i])))
            done = term or trunc
        if not done or info['reason'] != 'success' or info['line_crossings'] != 0:
            raise ValueError('Stored actions do not produce a clean complete success')
        if observation_error > 1e-6 or reward_error > 1e-4:
            raise ValueError('Stored observations or rewards differ')
        return dict(id=row['id'], split=row['split'], target=info['target_id'],
                    observation_error=observation_error, reward_error=reward_error)
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    root = Path(a.dataset)
    config = load_config(root/'config.yaml')
    description = json.loads((root/'dataset.json').read_text())
    jobs = []
    for split in ['train', 'dev']:
        path = root/(split+'.npz')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == description['splits'][split]['sha256']
        with np.load(path) as data:
            for row in description['episodes']:
                if row['split'] != split:
                    continue
                mask = data['episode_ids'] == row['npz_episode_id']
                jobs.append((config, row, data['observations'][mask], data['actions'][mask], data['rewards'][mask]))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(verify, jobs))
    report = dict(verified=len(rows), teacher_at_replay=False, commands_sent=False, rows=rows)
    (root/'independent_replay.json').write_text(json.dumps(report, indent=2)+'\n')
    print({k:v for k,v in report.items() if k != 'rows'})


if __name__ == '__main__':
    main()
