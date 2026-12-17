"""Validation-only retention checks; never modify actions or train on labels."""
import math


def metrics(episodes, *, rear_breakdown=False):
    if not episodes:raise ValueError('Empty maneuver validation')
    out=dict(attempts=len(episodes),
        parallel_success=sum(r['parking_style']=='parallel' and r['reason']=='success' and not r.get('line_crossings',0) for r in episodes),
        other_success=sum(r['parking_style']!='parallel' and r['reason']=='success' and not r.get('line_crossings',0) for r in episodes),
        switches=sum(r['gear_switches'] for r in episodes),
        ready_failures=sum(r['parking_ready_failure'] for r in episodes))
    if rear_breakdown:
        out['rear_switches']=sum(r['gear_switches'] for r in episodes if r['parking_style']!='parallel')
        out['rear_ready_failures']=sum(r['parking_ready_failure'] for r in episodes if r['parking_style']!='parallel')
    return out


def decision(current, anchor, rule):
    if current['attempts']!=anchor['attempts']:raise ValueError('Maneuver evaluation coverage changed')
    loss=int(rule.get('allowed_success_loss_per_family',1))
    ratio=float(rule.get('maximum_switch_ratio',1.25))
    if loss<0 or not math.isfinite(ratio) or ratio<1:raise ValueError('Invalid maneuver retention tolerance')
    ignore_parallel=bool(rule.get('ignore_parallel',False))
    families=('other_success',) if ignore_parallel else ('parallel_success','other_success')
    reasons=[]
    initial=rule.get('reference_metrics',anchor)
    for name in families:
        # A tolerated one-case tradeoff must not accumulate into forgetting
        # after a series of accepted checkpoints.
        floor=max(anchor[name]-loss,initial[name]-loss)
        if current[name]<floor:reasons.append(name)
    sw_key='rear_switches' if (ignore_parallel and 'rear_switches' in current and 'rear_switches' in anchor) else 'switches'
    rf_key='rear_ready_failures' if (ignore_parallel and 'rear_ready_failures' in current and 'rear_ready_failures' in anchor) else 'ready_failures'
    if current[sw_key]>max(anchor[sw_key]+10,anchor[sw_key]*ratio):reasons.append('repeated_shifts')
    if current[rf_key]>anchor[rf_key]:reasons.append('missed_parking_stops')
    # Retain actual net improvements within the same family/safety bounds.
    # Otherwise a better accepted policy can be lost on the next rollback.
    retained=not reasons
    total=sum(current[k]for k in families)
    previous_total=sum(anchor[k]for k in families)
    improved=(total>previous_total or
              current[sw_key]<anchor[sw_key]*.95 or current[rf_key]<anchor[rf_key])
    promote_ratio=float(rule.get('promote_switch_ratio',1.1))
    if not math.isfinite(promote_ratio) or promote_ratio<1:raise ValueError('Invalid promote switch ratio')
    promote=retained and total>=previous_total and improved and current[sw_key]<=max(anchor[sw_key]+5,anchor[sw_key]*promote_ratio)
    return dict(retained=retained,promote=promote,reasons=reasons)


def learning_rate_after_rejections(current, failures, rule):
    spec=rule.get('learning_rate_backoff')
    if not spec:return current
    after=int(spec['after_rejections']);factor=float(spec['factor']);floor=float(spec['minimum'])
    if after<1 or not 0<factor<1 or not math.isfinite(floor) or not 0<floor<=current:
        raise ValueError('Invalid rejection learning-rate backoff')
    return max(floor,current*factor) if failures>=after else current


def learning_rate_after_acceptance(current, acceptances, rule):
    spec=rule.get('learning_rate_recovery')
    if not spec:return current
    after=int(spec['after_acceptances']);factor=float(spec['factor']);ceiling=float(spec['maximum'])
    if after<1 or not math.isfinite(factor) or factor<=1 or not math.isfinite(ceiling) or ceiling<current:
        raise ValueError('Invalid acceptance learning-rate recovery')
    return min(ceiling,current*factor) if acceptances>=after else current
