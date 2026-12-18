"""Paired entry-rehearsal experiment using one frozen checkpoint and one PPO seed."""
import argparse
import json
from pathlib import Path
import hashlib
from parking_rl.env import load_config
from parking_rl.learning import TrainingSession, train, fixed_cases, write_json
from parking_rl.multimap_env import MultiMapParkingEnv
from parking_rl.fresh_multimap_training import assessment, balanced_cases, write_config


def run(root, arm):
    project = Path((root/'project.txt').read_text())
    config = load_config(root/'base.yaml')
    config['multimap_training']['start_stage'] = 2
    config['training'].update(seed=2026112007, stop_file=str(root/'STOP'))
    if arm == 'candidate':
        dataset = root/'new_samples.npz'
        config['training']['stability_guard']['extra_imitation'] = {
            'dataset': str(dataset), 'sha256': hashlib.sha256(dataset.read_bytes()).hexdigest(),
            'batch_fraction': .25}
    folder = root/arm
    manifest = project/'validation_stage_2.json'
    if not (folder/'benchmark.json').exists():
        session = TrainingSession()
        try:
            train(config, folder, 4096, manifest, root/'source', env_factory=MultiMapParkingEnv, session=session)
        finally:
            session.close()
    for stage in (2, 1, 0):
        path = folder/f'eval_{stage}.json'
        if path.exists():
            continue
        cases = fixed_cases(project/f'validation_stage_{stage}.json')
        if stage < 2:
            cases = balanced_cases(cases, 36)
        result = assessment(folder/'final', config, cases, folder, workers=4)
        write_json(path, result)
        print(arm, stage, result['aggregate']['clean_success_rate'], flush=True)
    write_config(folder/'evaluation_config.yaml',config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('arm',choices=['control','candidate'])
    args = parser.parse_args()
    run(args.root.resolve(),args.arm)
