"""Conservative, map-backed exclusions from the *nominal comfort* model only.

This is neither object classification nor collision permission. A zero reported
velocity is insufficient evidence. Only explicit mapped structures, separated
from every physical mapped lane and the whole tracking-error-expanded body
sweep, can be omitted. All hard collision/guardian inputs must remain intact.
"""
from dataclasses import replace
import math

import numpy as np

from morai_common.collision import collides
from .candidate_collision import occupied_polygon


_STRUCTURES = frozenset(('guardrail', 'concrete_barrier', 'concrete_wall', 'wall', 'building'))
_ENTRY_POSITION_M = .5
_ENTRY_HEADING_RAD = .25


def _finite_number(value, minimum=0.):
    return (not isinstance(value, (bool, np.bool_)) and
            math.isfinite(float(value)) and float(value) >= minimum)


def _points(value):
    points = np.asarray(value, float)
    if points.ndim != 2 or points.shape[1] not in (2, 3) or len(points) < 2:
        raise ValueError('Invalid map polyline')
    if not np.isfinite(points).all():
        raise ValueError('Invalid map polyline')
    return points[:, :2]


def _point_segment_distance2(points, a, b):
    edge = b-a
    norm = float(edge @ edge)
    if norm <= 0.:
        return np.sum((points-a)**2, axis=1)
    fraction = np.clip((points-a) @ edge/norm, 0., 1.)
    return np.sum((points-a-fraction[:, None]*edge)**2, axis=1)


def _overlapping_aabbs(lower, upper, lo, hi):
    # Four column comparisons avoid two temporary N×2 arrays/reductions. The
    # inclusive bounds and original segment order are exactly unchanged.
    return np.flatnonzero((upper[:, 0] >= lo[0]) & (upper[:, 1] >= lo[1]) &
                          (lower[:, 0] <= hi[0]) & (lower[:, 1] <= hi[1]))


def _segment_polygon_distance2(a, b, polygon):
    """Exact distance, including segment crossing or contained in a polygon."""
    edge = np.roll(polygon, -1, axis=0)-polygon
    edges = np.vstack((edge, b-a))
    axes = np.column_stack((-edges[:, 1], edges[:, 0]))
    axes = axes[np.any(axes != 0., axis=1)]
    projected = polygon @ axes.T
    segment = np.asarray([a, b]) @ axes.T
    if not np.any((projected.max(axis=0) < segment.min(axis=0)) |
                  (segment.max(axis=0) < projected.min(axis=0))):
        return 0.
    distance = float(np.min(_point_segment_distance2(polygon, a, b)))
    # Same endpoint-to-edge distances in one batch. The former Python loop
    # allocated arrays and called NumPy once per polygon edge on every nearby
    # road segment. Keep zero-length edges equivalent to point distances.
    delta=np.asarray([a,b])[:,None,:]-polygon[None,:,:]
    norm=np.sum(edge*edge,axis=1)
    fraction=np.divide(np.sum(delta*edge[None,:,:],axis=2),norm[None,:],
                       out=np.zeros((2,len(polygon))),where=norm[None,:]>0.)
    residual=delta-np.clip(fraction,0.,1.)[:,:,None]*edge[None,:,:]
    return min(distance,float(np.min(np.sum(residual*residual,axis=2))))


def _identity(obj, key):
    if not isinstance(obj, dict):
        return None
    value = obj.get(key)
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    return value if isinstance(value, str) else None


def _junction_bounds(rows, margin):
    """Bound connected type-1 connector domains, never joining through roads.

    MGeo lane capsules do not prove the spaces between junction connectors are
    outside pavement. These deliberately broad boxes only *retain* objects.
    Missing endpoint metadata leaves a connector as its own bounded component.
    """
    parent = list(range(len(rows)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    nodes = {}
    for i, (_, _, endpoints) in enumerate(rows):
        for node in endpoints:
            if node is None:
                continue
            if node in nodes:
                parent[find(i)] = find(nodes[node])
            else:
                nodes[node] = i
    groups = {}
    for i, (points, half_width, _) in enumerate(rows):
        group = groups.setdefault(find(i), [])
        group.append((points, half_width))
    lower, upper = [], []
    for group in groups.values():
        points = np.vstack([item[0] for item in group])
        radius = max(item[1] for item in group)+margin
        lower.append(points.min(axis=0)-radius)
        upper.append(points.max(axis=0)+radius)
    return np.asarray(lower).reshape(-1, 2), np.asarray(upper).reshape(-1, 2)


class OffroadComfortFilter:
    """Read immutable MGeo rows; return retained object references and evidence.

    Missing/invalid road widths invalidate the complete road-domain proof. A
    structure with missing width has only its supplied centreline plus the map
    margin; no wall thickness, semantic class, or missing geometry is invented.
    """

    def __init__(self, road_rows, structure_rows, map_margin_m):
        self.available = False
        self.unavailable_reason = 'ROAD_MAP_UNAVAILABLE'
        self.structures = []
        self.structure_lo = np.empty((0, 2))
        self.structure_hi = np.empty((0, 2))
        self.junction_lo = np.empty((0, 2))
        self.junction_hi = np.empty((0, 2))
        self.map_margin_m = 0.
        try:
            if not _finite_number(map_margin_m):
                raise ValueError('Invalid map margin')
            self.map_margin_m = float(map_margin_m)
            starts, ends, widths, identities, connectors = [], [], [], [], []
            for row in road_rows:
                lazy = row.get('lazy_init', False)
                if not isinstance(lazy, (bool, np.bool_)):
                    raise ValueError('Invalid lazy link metadata')
                if lazy:
                    continue
                points = _points(row['points'])
                ws, we = row['width_start'], row['width_end']
                if not _finite_number(ws, 1e-9) or not _finite_number(we, 1e-9):
                    raise ValueError('Missing or invalid physical road width')
                segments = [(a, b) for a, b in zip(points[:-1], points[1:]) if np.any(a != b)]
                if not segments:
                    raise ValueError('Physical road has no extent')
                if str(row.get('link_type')) == '1':
                    endpoints = []
                    for key in ('from_node_idx', 'to_node_idx'):
                        value = row.get(key)
                        endpoints.append(str(value) if isinstance(value, (str, int)) else None)
                    connectors.append((points, max(float(ws), float(we))/2., endpoints))
                for a, b in segments:
                    starts.append(a); ends.append(b)
                    widths.append(max(float(ws), float(we))/2.)
                    identities.append(str(row.get('idx', '')))
            if not starts:
                raise ValueError('No physical map roads')
            self.starts, self.ends = np.asarray(starts), np.asarray(ends)
            self.radii = np.asarray(widths)+self.map_margin_m
            self.road_ids = identities
            self.road_lo = np.minimum(self.starts, self.ends)-self.radii[:, None]
            self.road_hi = np.maximum(self.starts, self.ends)+self.radii[:, None]
            self.junction_lo, self.junction_hi = _junction_bounds(connectors, self.map_margin_m)
            self.available = True
            self.unavailable_reason = None
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
            return
        # Unusable structure metadata never supplies static evidence.
        try:
            iterator = iter(structure_rows)
        except TypeError:
            return
        for row in iterator:
            try:
                if row.get('name') not in _STRUCTURES:
                    continue
                points = _points(row['points'])
                width = row.get('width')
                if width is None:
                    width = 0.
                if not _finite_number(width):
                    continue
                radius = float(width)/2.+self.map_margin_m
                for a, b in zip(points[:-1], points[1:]):
                    if np.any(a != b):
                        self.structures.append((a, b, radius, str(row.get('idx', '')), row['name']))
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
                continue
        if self.structures:
            # Whole-polygon containment in a capsule requires containment in
            # its AABB. Include the exact check's squared-distance tolerance,
            # including radius zero, so this optimization changes no verdict.
            a = np.asarray([item[0] for item in self.structures])
            b = np.asarray([item[1] for item in self.structures])
            radii = np.sqrt(np.asarray([item[2] for item in self.structures])**2+1e-12)
            self.structure_lo = np.minimum(a, b)-radii[:, None]-1e-12
            self.structure_hi = np.maximum(a, b)+radii[:, None]+1e-12

    def _path(self, xy, yaw, pose, envelope):
        xy, yaw, pose = np.asarray(xy, float), np.asarray(yaw, float), np.asarray(pose, float)
        if (xy.ndim != 2 or xy.shape[1] != 2 or not 2 <= len(xy) <= 1000 or
                yaw.shape != (len(xy),) or pose.shape != (4,) or
                not all(np.isfinite(v).all() for v in (xy, yaw, pose))):
            raise ValueError('Invalid active path')
        distance = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        if np.any(distance <= 1e-7) or np.any(distance > 1.5):
            raise ValueError('Disconnected active path')
        if (np.linalg.norm(xy[0]-pose[:2]) > _ENTRY_POSITION_M or
                abs((yaw[0]-pose[2]+math.pi) % (2*math.pi)-math.pi) > _ENTRY_HEADING_RAD):
            raise ValueError('Unvalidated path entry')
        for name in ('front', 'rear', 'half_width', 'margin', 'step'):
            if not _finite_number(getattr(envelope, name)):
                raise ValueError('Invalid body geometry')
        if envelope.front <= 0. or envelope.half_width <= 0. or self.map_margin_m < envelope.margin:
            raise ValueError('Insufficient map margin or body geometry')
        # The Euclidean displacement of any padded body corner under a .25rad
        # heading error is <=2R*sin(.25/2). Rectangular expansion contains that
        # disk plus the existing .5m translational tracking tolerance.
        radius = math.hypot(max(envelope.front, envelope.rear)+envelope.margin,
                            envelope.half_width+envelope.margin)
        tracking_buffer = _ENTRY_POSITION_M+2.*radius*math.sin(_ENTRY_HEADING_RAD/2.)
        checked = replace(envelope, margin=envelope.margin+tracking_buffer, continuous_polygon_sweep=True)
        return np.vstack((pose[:2], xy)), np.r_[pose[2], yaw], checked, tracking_buffer

    def possible_static_match(self, objects):
        """Cheap necessary-condition preflight, never a collision permission.

        FALSE means no object's unexpanded full polygon AABB could fit any
        mapped structure capsule AABB. Nonnegative padding only expands this
        bound. Invalid/missing input returns TRUE for full fail-closed handling;
        an unavailable map returns FALSE and must be audited as unavailable.
        """
        if not self.available:
            return False
        try:
            for obj in objects:
                polygon = np.asarray(obj['polygon'], float)
                if (polygon.ndim != 2 or polygon.shape[1] != 2 or not 3 <= len(polygon) <= 1000 or
                        not np.isfinite(polygon).all() or np.linalg.matrix_rank(polygon-polygon[0], tol=1e-9) < 2 or
                        not _finite_number(obj.get('extra_padding', 0.)) or
                        not _finite_number(obj.get('association_uncertainty_m', 0.))):
                    return True
                lo, hi = polygon.min(axis=0), polygon.max(axis=0)
                if np.any(np.all(lo >= self.structure_lo, axis=1) & np.all(hi <= self.structure_hi, axis=1)):
                    return True
            return False
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError, np.linalg.LinAlgError):
            return True

    def _reason(self, obj, xy, yaw, envelope):
        size = np.asarray(obj['size'], float)
        center = np.asarray(obj['center'], float)
        if (size.ndim != 1 or len(size) < 2 or center.ndim != 1 or len(center) < 2 or
                not np.isfinite(size).all() or not np.isfinite(center).all() or np.any(size[:2] <= 0.) or
                not _finite_number(obj.get('extra_padding', 0.)) or not math.isfinite(float(obj['yaw']))):
            raise ValueError('Invalid occupancy')
        raw = obj.get('polygon')
        if raw is not None:
            raw = np.asarray(raw, float)
            if raw.ndim != 2 or raw.shape[1] != 2 or not 3 <= len(raw) <= 1000 or not np.isfinite(raw).all():
                raise ValueError('Invalid occupancy polygon')
            if np.linalg.matrix_rank(raw-raw[0], tol=1e-9) < 2:
                raise ValueError('Degenerate occupancy polygon')
        association = obj.get('association_uncertainty_m', 0.)
        if not _finite_number(association):
            raise ValueError('Invalid association uncertainty')
        expanded = dict(obj, extra_padding=float(obj.get('extra_padding', 0.))+float(association))
        polygon = occupied_polygon(expanded)
        velocity = np.asarray(obj.get('velocity', [0., 0.]), float)
        if (velocity.shape not in ((2,), (3,)) or not np.isfinite(velocity).all() or np.any(velocity != 0.) or
                not _finite_number(obj.get('velocity_uncertainty', 0.)) or
                float(obj.get('velocity_uncertainty', 0.)) != 0. or
                not math.isfinite(float(obj.get('turn_rate', 0.))) or float(obj.get('turn_rate', 0.)) != 0.):
            return 'MOTION_OR_UNCERTAINTY', {}
        if any(obj.get(key, False) is not False for key in ('partial', 'coasting', 'surface_only', 'unverified_motion')):
            return 'INCOMPLETE_OBSERVATION', {}
        lo, hi = polygon.min(axis=0), polygon.max(axis=0)
        nearby = _overlapping_aabbs(self.road_lo, self.road_hi, lo, hi)
        for i in nearby:
            gap2 = _segment_polygon_distance2(self.starts[i], self.ends[i], polygon)
            if gap2 <= self.radii[i]**2+1e-12:
                return 'ROAD_OVERLAP', {'road_id': self.road_ids[i],
                    'road_clearance_m': math.sqrt(max(0., gap2))-float(self.radii[i])}
        if np.any(np.all(self.junction_hi >= lo, axis=1) & np.all(self.junction_lo <= hi, axis=1)):
            return 'JUNCTION_DOMAIN_UNCERTAIN', {}
        match = None
        possible = np.flatnonzero(np.all(lo >= self.structure_lo, axis=1) &
                                  np.all(hi <= self.structure_hi, axis=1))
        for i in possible:
            a, b, radius, identity, name = self.structures[i]
            if np.all(_point_segment_distance2(polygon, a, b) <= radius*radius+1e-12):
                match = {'structure_id': identity, 'structure_name': name}
                break
        if match is None:
            return 'NO_EXPLICIT_STATIC_MAP_MATCH', {}
        # Padding has already been included in polygon, preventing a second
        # minimum-width/padding application in the shared continuous sweep.
        normalized = dict(obj, polygon=polygon, size=np.maximum(size, .3), extra_padding=0.)
        if collides(xy, yaw, [normalized], envelope):
            return 'BODY_SWEEP_OR_TRACKING_ALLOWANCE', match
        return 'EXCLUDED_MAPPED_OFFROAD_STRUCTURE', match

    def filter(self, objects, xy, yaw, pose, envelope):
        """Keep original references; never alter the caller's hard-obstacle list."""
        original = list(objects)
        audit = dict(model='OFFROAD_COMFORT_ONLY', available=self.available,
                     hard_obstacles_unchanged=True, input_count=len(original), excluded_count=0,
                     map_margin_m=self.map_margin_m, junction_zone_count=len(self.junction_lo), objects=[])
        if not self.available:
            audit['reason'] = self.unavailable_reason
            return original, audit
        try:
            xy, yaw, checked, buffer = self._path(xy, yaw, pose, envelope)
            audit['tracking_buffer_m'] = buffer
        except (ValueError, TypeError, AttributeError, OverflowError):
            audit['reason'] = 'PATH_OR_BODY_UNAVAILABLE'
            return original, audit
        result = []
        for index, obj in enumerate(original):
            try:
                reason, evidence = self._reason(obj, xy, yaw, checked)
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
                reason, evidence = 'OBJECT_GEOMETRY_UNAVAILABLE', {}
            excluded = reason == 'EXCLUDED_MAPPED_OFFROAD_STRUCTURE'
            if not excluded:
                result.append(obj)
            audit['objects'].append(dict(index=index, id=_identity(obj, 'id'), source_id=_identity(obj, 'source_id'),
                                         excluded=excluded, reason=reason, **evidence))
        audit['excluded_count'] = len(original)-len(result)
        return result, audit
