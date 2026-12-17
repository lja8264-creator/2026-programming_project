"""Display-only contact between a candidate polyline and observed occupancy.

No ego footprint, uncertainty expansion or predicted object motion is added.
Executable-path and braking checks retain their separate swept-body policy.
"""
import math
import numpy as np


def observed_outline(obstacle):
    polygon = obstacle.get('polygon')
    if polygon is not None:
        polygon = np.asarray(polygon, float)
    else:
        half = np.asarray(obstacle['size'], float)[:2]/2.
        angle = float(obstacle['yaw'])
        c, s = math.cos(angle), math.sin(angle)
        polygon = (np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
                   * half @ np.array([[c, s], [-s, c]])
                   + np.asarray(obstacle['center'], float)[:2])
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all():
        raise ValueError('Invalid observed display outline')
    return polygon


def _cross(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def line_contact_station(xy, polygon):
    """First inclusive line/polygon contact, including between path samples."""
    xy, polygon = np.asarray(xy, float), np.asarray(polygon, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
        raise ValueError('Invalid display polyline')
    delta = np.diff(xy, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    arc = np.r_[0., lengths.cumsum()]
    lo, hi = polygon.min(axis=0), polygon.max(axis=0)
    candidates = np.flatnonzero(np.all(np.maximum(xy[:-1], xy[1:]) >= lo, axis=1)
        & np.all(np.minimum(xy[:-1], xy[1:]) <= hi, axis=1))
    if not len(candidates):
        return None
    a = xy[candidates, None, :]
    r = delta[candidates, None, :]
    c = polygon[None, :, :]
    edge = (np.roll(polygon, -1, axis=0)-polygon)[None, :, :]
    gap = c-a
    denominator = _cross(r, edge)
    parallel = np.abs(denominator) <= 1e-12
    divisor = np.where(parallel, 1., denominator)
    t, u = _cross(gap, edge)/divisor, _cross(gap, r)/divisor
    hit = ~parallel & (t >= 0.) & (t <= 1.) & (u >= 0.) & (u <= 1.)
    first = np.min(np.where(hit, t, np.inf), axis=1)
    # Parallel, collinear segments can touch or overlap along a polygon edge.
    norm2 = np.sum(r*r, axis=2)
    collinear = parallel & (np.abs(_cross(gap, r)) <= 1e-12) & (norm2 > 0.)
    begin = np.sum(gap*r, axis=2)/np.maximum(norm2, 1e-30)
    end = np.sum((gap+edge)*r, axis=2)/np.maximum(norm2, 1e-30)
    lower, upper = np.minimum(begin, end), np.maximum(begin, end)
    overlap = collinear & (upper >= 0.) & (lower <= 1.)
    first = np.minimum(first, np.min(np.where(overlap, np.maximum(0., lower), np.inf), axis=1))
    # A segment can start inside without intersecting any edge (closed polygon).
    y = a[..., 1]
    cy, dy = c[..., 1], (c+edge)[..., 1]
    crossing = (cy > y) != (dy > y)
    edge_y = np.where(np.abs(edge[..., 1]) > 1e-30, edge[..., 1], 1.)
    intersection_x = c[..., 0]+(y-cy)*edge[..., 0]/edge_y
    inside = np.sum(crossing & (a[..., 0] < intersection_x), axis=1) % 2 == 1
    edge_norm2 = np.sum(edge*edge, axis=2)
    projection = np.sum((a-c)*edge, axis=2)
    on_edge = ((np.abs(_cross(a-c, edge)) <= 1e-12)
               & (projection >= 0.) & (projection <= edge_norm2) & (edge_norm2 > 0.)).any(axis=1)
    first[inside | on_edge] = 0.
    finite = np.isfinite(first)
    distances = arc[candidates[finite]]+first[finite]*lengths[candidates[finite]]
    return float(distances.min()) if len(distances) else None


def displayed_candidate(path, objects):
    """Copy a display view; never mutate planning decisions or original data."""
    contacts = [(int(ob.get('id', i)), line_contact_station(path['xy'], observed_outline(ob)))
                for i, ob in enumerate(objects)]
    contacts = [(ident, station) for ident, station in contacts if station is not None]
    state = 'RED' if contacts else 'BLUE' if path['state'] == 'BLUE' else 'YELLOW'
    return dict(path, state=state, classification_state=path['state'],
        full_body_obstacle_blocked=path.get('body_sweep_blocked',path['obstacle_blocked']),
        full_body_blocking_obstacle_ids=list(path.get('body_sweep_blocking_ids',path['blocking_obstacle_ids'])),
        execution_reasons=list(path['reasons']),
        reasons=['OBSERVED_OUTLINE_CONTACT'] if contacts else [],
        blocking_obstacle_ids=[ident for ident, _ in contacts],
        first_collision_distance_m=min((station for _, station in contacts), default=None),
        display_collision_basis='POLYLINE_OBSERVED_OUTLINE_CONTACT')
