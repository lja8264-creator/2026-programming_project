"""Immutable per-target PPO releases. No trajectory generation or action mixing."""
import hashlib
import json
from pathlib import Path

DEFAULT_PPO_BUNDLE='rear_parking/deployments/morai_ppo_v10_trained_20261115'
DEFAULT_PPO_CONFIG=DEFAULT_PPO_BUNDLE+'/catalog.yaml'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_deployment(config,bundle,target):
    root=Path(bundle);manifest=root/'deployment.json'
    if not manifest.exists():return config,bundle
    record=json.loads(manifest.read_text())
    if record.get('format')!=1:raise ValueError('Unknown PPO deployment format')
    if digest(config)!=record['catalog_sha256']:raise ValueError('Deployment catalog changed')
    route=record['targets'].get(target)
    if route is None:raise ValueError('Target not present in PPO deployment')
    policy=record['policies'][route['policy']]
    directory=root/policy['bundle'];runtime=root/policy['config']
    if digest(runtime)!=policy['config_sha256']:raise ValueError('Frozen runtime configuration changed')
    for name,expected in policy['sha256'].items():
        if digest(directory/name)!=expected:raise ValueError('Frozen deployed PPO file changed: '+name)
    return runtime,directory
