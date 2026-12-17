"""Widen only the global-route bends a car cannot track, never intersection turns.

A bend whose radius (2 m heading window) is below ``min_radius_m`` and that lies on
a link without a turn signal (``related_signal`` None/'straight') is replaced by a
locally Gaussian-smoothed curve: the heading change is spread over a longer
distance, so the car takes a wider arc. Each candidate must keep the full vehicle
body on the route's mapped road (the same LatticeRoad check the executor uses);
otherwise the original geometry is kept. Turn links are never modified.
"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .lattice_core import vehicle_samples

UNPROTECTED_SIGNALS = (None, '', 'straight')


def _arc(xy):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]


def _radius_profile(xy, window_m=2., step_m=.25):
    """|curvature| per input point from the heading change over ``window_m``."""
    s = _arc(xy)
    grid = np.arange(0., s[-1], step_m)
    if len(grid) < 4:
        return np.zeros(len(xy))
    gx, gy = np.interp(grid, s, xy[:, 0]), np.interp(grid, s, xy[:, 1])
    heading = np.unwrap(np.arctan2(np.diff(gy), np.diff(gx)))
    w = max(1, int(round(window_m / step_m)))
    k = np.zeros(len(grid))
    if len(heading) > w:
        k[w // 2:w // 2 + len(heading) - w] = np.abs(heading[w:] - heading[:-w]) / window_m
    return np.interp(s, grid, k)


def _protected_points(xy, link_ids, links):
    """True where the nearest route link carries a turn signal (intersection turn)."""
    best = np.full(len(xy), np.inf)
    protected = np.zeros(len(xy), bool)
    for key in dict.fromkeys(link_ids):
        row = links.get(key)
        if row is None:
            continue
        pts = np.asarray(row['points'], float)[:, :2]
        if len(pts) < 2:
            continue
        a, b = pts[:-1], pts[1:]
        v = b - a
        l2 = np.maximum((v * v).sum(axis=1), 1e-12)
        t = np.clip(((xy[:, None, :] - a[None]) * v[None]).sum(axis=2) / l2[None], 0., 1.)
        d = np.linalg.norm(xy[:, None, :] - (a[None] + t[..., None] * v[None]), axis=2).min(axis=1)
        closer = d < best
        best[closer] = d[closer]
        protected[closer] = row.get('related_signal') not in UNPROTECTED_SIGNALS
    return protected


def widen_tight_bends(xy, link_ids, links, road, cfg, min_radius_m=8., target_radius_m=10.,
                      sigmas_m=(1., 1.5, 2., 2.5, 3., 3.5, 4., 5.), edge_keepout_m=8., max_passes=6,
                      min_gain_m=1.):
    """Return (xy, audit). ``links`` maps link id -> map row; ``road`` is the route LatticeRoad."""
    xy = np.asarray(xy, float)
    audit = dict(enabled=True, min_radius_m=min_radius_m, target_radius_m=target_radius_m, bends=[])
    if road is None or xy.ndim != 2 or len(xy) < 5 or not np.isfinite(xy).all():
        audit['reason'] = 'INPUT_UNAVAILABLE'
        return xy.copy(), audit
    protected = _protected_points(xy, link_ids, links)
    out = xy.copy()
    skipped = np.zeros(len(xy), bool)
    for _ in range(max_passes):
        s = _arc(out)
        k = _radius_profile(out)
        tight = (k > 1. / min_radius_m) & ~protected & ~skipped
        tight &= (s > edge_keepout_m) & (s < s[-1] - edge_keepout_m)
        if not tight.any():
            break
        i = int(np.argmax(np.where(tight, k, 0.)))
        center, r0 = float(s[i]), 1. / max(float(k[i]), 1e-9)
        step = float(np.median(np.diff(s)))
        chosen = None
        for sigma in sigmas_m:
            span = 3. * sigma + 2.5 * sigma          # filter support + blend ramp
            touched = np.abs(s - center) < span
            if (protected & touched).any() or center - span < 0. or center + span > s[-1]:
                break                                 # would bend an intersection turn or the route ends
            smooth = gaussian_filter1d(out, sigma / step, axis=0, mode='nearest', truncate=3.)
            ramp = np.clip(1. - np.maximum(0., np.abs(s - center) - 3. * sigma) / (2.5 * sigma), 0., 1.)
            ramp = ramp ** 3 * (10. - 15. * ramp + 6. * ramp ** 2)
            trial = out + (smooth - out) * ramp[:, None]
            yaw = np.unwrap(np.arctan2(np.gradient(trial[:, 1]), np.gradient(trial[:, 0])))
            if not road.contains(vehicle_samples(trial, yaw, cfg, 0.), yaw):
                break                                 # wider ones leave the road too
            kt = _radius_profile(trial)
            local_r = 1. / max(float(kt[touched].max()), 1e-9)
            if chosen is None or local_r > chosen[1] + 1e-6:
                chosen = (sigma, local_r, trial, float(np.linalg.norm(trial - out, axis=1).max()))
            if local_r >= target_radius_m:
                break
        x, y = float(out[i, 0]), float(out[i, 1])
        if chosen is None or chosen[1] < min(target_radius_m, r0 + min_gain_m):
            audit['bends'].append(dict(at=[round(x, 2), round(y, 2)], radius_m=round(r0, 2), widened=False))
            skipped |= np.abs(s - center) < 3.
            continue
        out = chosen[2]
        audit['bends'].append(dict(at=[round(x, 2), round(y, 2)], radius_m=round(r0, 2), widened=True,
                                   new_radius_m=round(chosen[1], 2), sigma_m=chosen[0],
                                   max_shift_m=round(chosen[3], 2)))
        skipped |= np.abs(_arc(out) - center) < 3. * chosen[0]
    audit['protected_turn_points'] = int(protected.sum())
    audit['reason'] = 'WIDENED' if any(b['widened'] for b in audit['bends']) else 'NO_CHANGE'
    return out, audit
