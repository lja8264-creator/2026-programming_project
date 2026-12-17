"""Accumulate stopped time on distinct MORAI object observations."""
import numpy as np


class StoppedLead:
    def __init__(self, duration):
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid stopped lead observation duration')
        self.duration = duration
        self.reset()

    def reset(self):
        self.lead = None
        self.elapsed = 0.
        self.misses = 0
        self.stamp = None
        self.seen_stamp = None
        self.visible = False
        self.released = False

    def update(self, stamp, vehicles, complete, detect):
        if self.stamp == stamp:
            return
        if self.stamp is not None and stamp < self.stamp:
            self.reset()
        self.stamp = stamp
        previous_visible = self.visible
        self.visible = self.released = False
        if self.lead is None:
            current = detect([v for v in vehicles if np.linalg.norm(v['velocity']) <= .3])
        else:
            close = [v for v in vehicles if np.linalg.norm(v['center'] - self.lead['center']) <= 1.
                     and np.max(np.abs(v['size'][:2] - self.lead['size'][:2])) < .75]
            current = next((v for v in close if v['id'] == self.lead['id']), None)
            if current is None and len(close) == 1:
                current = close[0]
            if current is None and (not complete or close):
                self.misses = 0
            if current is None and complete and not close:
                self.misses += 1
                if self.misses >= 3:
                    self.lead = self.seen_stamp = None
                    self.elapsed = 0.
                    self.released = True
        if current is None:
            return
        if np.linalg.norm(current['velocity']) >= 1.:
            self.reset()
            self.stamp = stamp
            self.released = True
            return
        if self.seen_stamp is not None:
            dt = (stamp - self.seen_stamp) / 1e9
            if dt > 2.0:
                if self.elapsed + 1e-9 < self.duration:
                    self.elapsed = 0.
            elif previous_visible:
                self.elapsed += min(dt, .5)
        self.lead = current
        self.seen_stamp = stamp
        self.misses = 0
        self.visible = True

    @property
    def ready(self):
        return self.visible and self.elapsed + 1e-9 >= self.duration
