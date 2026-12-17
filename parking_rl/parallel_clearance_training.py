"""Extend the existing training clearance cost to parallel targets only.

The surveyed map, real body/swept containment, other-bay exclusions, reset
distribution, PPO parameters and success rules remain those of the caller.
This is offline training configuration, not a deployed actuator change.
"""
import copy
from .boundary_clearance import validate


def configure(config):
    """Return a copy changing only the clearance rule's parallel target scope."""
    validate(config)
    rule = config.get('boundary_clearance_training')
    if rule is None:
        raise ValueError('Reuse an explicit clearance rule; do not invent reward settings')
    active = set(config['direct_ppo']['target_ids'])
    targets = [b['id'] for b in config['layout']['bays']
               if b.get('parking_style') == 'parallel' and b['id'] in active]
    if not targets:
        raise ValueError('No selected parallel targets')
    result = copy.deepcopy(config)
    result['boundary_clearance_training']['target_ids'] = list(dict.fromkeys(rule['target_ids'] + targets))
    validate(result)
    return result
