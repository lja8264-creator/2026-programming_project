"""MORAI lattice run only. Evaluate the current validated pose, never latch exit."""
import json
import math
import os
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _boundary(filename):
    try:
        zone = json.loads(Path(filename).read_text())
        if zone['name'] != 'katri_tunnel_1' or zone['frame'] != 'mgeo_local':
            return ()
        points = tuple((float(x), float(y)) for x, y in zone['polygon'])
        if len(points) != 4 or not all(math.isfinite(v) for p in points for v in p):
            return ()
        return tuple(zip(points, points[1:] + points[:1]))
    except (OSError, ValueError, KeyError, TypeError):
        return ()


def skip_sim_objects(state):
    filename = os.environ.get('MORAI_SIM_TUNNEL_ZONE')
    if not filename or state is None or state.header.frame_id != 'mgeo_local' or state.status != state.VALID:
        return False
    p = state.pose.position
    # Strict interior of the convex mapped tunnel. No approach, exit hold
    # or camera fallback extension. Invalid or missing configuration stays on.
    edges = _boundary(filename)
    cross = [(b-x)*(p.y-y)-(c-y)*(p.x-x) for (x,y),(b,c) in edges]
    return bool(cross) and (all(v > 0 for v in cross) or all(v < 0 for v in cross))
