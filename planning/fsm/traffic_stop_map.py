"""Route-specific MGeo controlled stop nodes. Coordinates m in map frame."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class StopTarget:
    key: str
    station_m: float
    node_id: str
    link_id: str
    signal_ids: tuple
    maneuver: str


class TrafficStopMap:
    def __init__(self, links, nodes, signals):
        self.links = {x['idx']: x for x in links}
        self.nodes = {x['idx']: x for x in nodes}
        self.all_signals = {x['idx']: x for x in signals}
        self.signals = {x['idx']: x for x in signals if x.get('type') == 'car'}
        self.controlled = {}
        for key, signal in self.signals.items():
            for link in signal.get('link_id_list', []):
                self.controlled.setdefault(link, []).append(key)

    def route_targets(self, reference, link_ids):
        xy = np.asarray(reference, float)
        if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
            raise ValueError('Invalid route geometry')
        v = np.diff(xy, axis=0)
        ds = np.linalg.norm(v, axis=1)
        if np.any(ds <= 1e-5):raise ValueError('Repeated route samples')
        arc = np.r_[0., np.cumsum(ds)]
        found = {};scores = {};passages=set()
        for link_id in link_ids:
            if link_id not in self.links:raise ValueError('Unknown route link')
            if link_id not in self.controlled:continue
            link = self.links[link_id]
            node = self.nodes[link['from_node_idx']]
            if not node.get('on_stop_line'):raise ValueError('Controlled link has no mapped stop node')
            point = np.asarray(node['point'], float)[:2]
            tangent = np.diff(np.asarray(link['points'], float)[:2, :2], axis=0)[0]
            norm = np.linalg.norm(tangent)
            if norm <= 1e-5:raise ValueError('Invalid controlled link heading')
            raw = np.sum((point-xy[:-1])*v, axis=1)/ds**2
            t = np.clip(raw, 0., 1.)
            distance = np.linalg.norm(xy[:-1]+t[:, None]*v-point, axis=1)
            aligned = (v @ (tangent/norm))/ds > .5
            indices = np.flatnonzero((distance <= 1.5) & aligned & (raw >= -1e-6) & (raw <= 1.+1e-6))
            if not len(indices):continue
            groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1)+1)
            for group in groups:
                i = int(group[np.argmin(distance[group])])
                station = float(arc[i]+t[i]*ds[i])
                passage=f'{node["idx"]}@{station:.3f}'
                passages.add(passage)
                # One route may revisit the same stop with another maneuver.
                # Associate each passage with its own downstream geometry.
                link_xy=np.asarray(link['points'],float)[:,:2]
                link_arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(link_xy,axis=0),axis=1))]
                extent=min(20.,float(link_arc[-1]),float(arc[-1]-station))
                if extent<2.:
                    # A destination at a stop line has too little downstream
                    # geometry to infer its turn, but its approach is valid.
                    # Retain the stop obligation with unknown permission;
                    # do not invalidate the whole route far before the line.
                    old=found.get(passage)
                    if old is None or old.maneuver=='unknown':
                        signals=set(self.controlled[link_id])
                        if old is not None:signals.update(old.signal_ids)
                        found[passage]=StopTarget(passage,station,node['idx'],link_id,
                            tuple(sorted(signals)),'unknown')
                        scores[passage]=float('inf')
                    continue
                offsets=np.linspace(0.,extent,21)
                expected=np.column_stack([np.interp(offsets,link_arc,link_xy[:,j]) for j in (0,1)])
                actual=np.column_stack([np.interp(station+offsets,arc,xy[:,j]) for j in (0,1)])
                score=float(np.sqrt(np.mean(np.sum((actual-expected)**2,axis=1))))
                if score>1.5:continue
                key = f'{node["idx"]}@{station:.3f}'
                target = StopTarget(key, station, node['idx'], link_id,
                    tuple(self.controlled[link_id]), str(link.get('related_signal') or 'straight'))
                if key in found:
                    if found[key].maneuver != target.maneuver and abs(scores[key]-score)<.25:
                        raise ValueError('Ambiguous route maneuver at stop line')
                    if scores[key]<=score:continue
                found[key] = target;scores[key]=score
        if passages-set(found):raise ValueError('Ambiguous route maneuver at stop line')
        return sorted(found.values(), key=lambda x: x.station_m)


def route_progress(reference, pose, previous=None):
    xy = np.asarray(reference, float);pose = np.asarray(pose, float)
    v = np.diff(xy, axis=0);ds = np.linalg.norm(v, axis=1)
    arc = np.r_[0., np.cumsum(ds)]
    t = np.clip(np.sum((pose[:2]-xy[:-1])*v, axis=1)/ds**2, 0., 1.)
    distance = np.linalg.norm(xy[:-1]+t[:, None]*v-pose[:2], axis=1)
    if previous is not None:
        allowed = (arc[:-1] >= previous-4.) & (arc[:-1] <= previous+15.)
        distance = np.where(allowed, distance, np.inf)
    i = int(np.argmin(distance))
    if not np.isfinite(distance[i]) or distance[i] > 8.:raise ValueError('Vehicle is outside the traffic route')
    return max(previous or 0., float(arc[i]+t[i]*ds[i]))
