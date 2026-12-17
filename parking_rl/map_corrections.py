"""Reconcile imported parking geometry with the surveyed training layout."""
import numpy as np
from shapely.geometry import LineString, Polygon, mapping, shape
from shapely.ops import unary_union

from .paint import entrance_segment


def remove_triangular_fragments(geometry):
    if geometry.is_empty:
        return geometry
    parts = list(getattr(geometry, 'geoms', (geometry,)))
    retained = []
    for part in parts:
        if part.geom_type == 'Polygon' and not part.interiors:
            # Ignore redundant vertices on a straight edge in either map frame.
            hull = part.convex_hull
            if hull.geom_type == 'Polygon' and len(hull.exterior.coords) == 4 and part.equals(hull):
                continue
        retained.append(part)
    return geometry if len(retained) == len(parts) else unary_union(retained)


def connect_surveyed_entrances(layout):
    if layout.get('geometry_source') != 'LIVE_RVIZ_PAINT_BOUNDARIES':
        return
    aisles = layout['aisle_polygons']
    road = unary_union([Polygon(points) for points in aisles])
    for bay in layout['bays']:
        if bay.get('catalog_state') != 'selectable':
            continue
        a, b = entrance_segment(bay)
        opening = LineString([a, b])
        if opening.difference(road).length < 1e-6 or road.intersection(opening).length == 0:
            continue
        direction = b - a
        outward = np.array([direction[1], -direction[0]]) / opening.length
        if outward @ (a - [bay['x'], bay['y']]) < 0:
            outward = -outward
        # Only bridge a clipped entrance tip when the full edge 20 cm
        # toward the aisle is on the road. Never fill internal holes.
        near, far = a + .20 * outward, b + .20 * outward
        if not road.covers(LineString([near, far])):
            continue
        strip = Polygon([a, b, far, near])
        gap = strip.difference(road)
        if gap.geom_type != 'Polygon' or gap.interiors or len(gap.exterior.coords) != 4:
            continue
        # Overlap the bay by a micron so rounding at the shared edge cannot
        # leave a zero-width crack after the polygon unions.
        aisles.append([(a - 1e-6 * outward).tolist(), (b - 1e-6 * outward).tolist(),
                       far.tolist(), near.tolist()])


def correct_imported_layout(layout):
    connect_surveyed_entrances(layout)
    for region in list(layout.get('forbidden_regions', [])):
        if not region['id'].startswith('unresolved_'):
            continue
        before = shape(region['geometry'])
        after = remove_triangular_fragments(before)
        if after.is_empty:
            layout['forbidden_regions'].remove(region)
        elif after is not before:
            region['geometry'] = mapping(after)
