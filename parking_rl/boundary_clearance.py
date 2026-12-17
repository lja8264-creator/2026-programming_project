"""Opt-in training cost for proximity, separate from physical containment."""
import math


def validate(config):
    rule=config.get('boundary_clearance_training')
    if rule is None:return
    if rule.get('schema')!='parking_boundary_clearance_v1':raise ValueError('Unknown boundary clearance schema')
    targets=rule.get('target_ids',[]);known={b['id'] for b in config['layout']['bays']}
    if not targets or len(set(targets))!=len(targets) or not set(targets)<=known:
        raise ValueError('Unknown or empty boundary clearance targets')
    margin=rule.get('soft_margin_m',0.);rate=rule.get('penalty_rate',0.)
    if not math.isfinite(margin) or margin<=0 or not math.isfinite(rate) or rate>=0:
        raise ValueError('Invalid boundary clearance margin/rate')
    if not config['simulation'].get('maneuver_drivable',False):
        raise ValueError('Boundary clearance training requires a drivable region')


def proximity_cost(clearance,seconds,rule):
    """Quadratic, per-second cost; no motion command or termination decision."""
    fraction=max(0.,1.-clearance/rule['soft_margin_m'])
    return rule['penalty_rate']*seconds*fraction*fraction
