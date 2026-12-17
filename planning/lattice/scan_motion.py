"""Estimate fast vehicle motion from distinct world-frame lidar scans."""
from collections import deque

import numpy as np


class ScanMotion:
    def __init__(self):
        self.history = deque(maxlen=16)
        self.confirmed = []

    def clear(self):
        self.history.clear()
        self.confirmed.clear()

    def update(self, objects, stamp, age, map_id):
        if self.history:
            previous, previous_map, _ = self.history[-1]
            if previous_map != map_id or stamp < previous or stamp - previous > .24:
                self.clear()
        candidates = []
        for obj in objects:
            length, width, height = obj['size']
            if (not obj.get('partial') and 2.8 <= length <= 6.5 and
                    1.1 <= width <= 2.6 and .65 <= height <= 2.8):
                candidates.append(obj)
        centers = np.array([obj['center'][:2] for obj in candidates]).reshape(-1, 2)
        if self.history and stamp == self.history[-1][0]:
            self.history.pop()
        while self.history and stamp - self.history[0][0] > .51:
            self.history.popleft()
        self.history.append((stamp, map_id, centers))
        if not 0 <= age <= .2:
            self.confirmed.clear()
            return
        retained = []
        for seen, previous in self.confirmed:
            elapsed = stamp - seen
            if elapsed <= 0. or elapsed + age > .25:
                continue
            expected = previous['center'][:2] + previous['velocity'] * elapsed
            if any(np.linalg.norm(obj['center'][:2] - expected) < 1.5 for obj in objects):
                continue
            retained.append((seen, previous))
            coast = dict(previous, coasting=True, last_observed=seen, partial=True,
                         support=None, velocity_uncertainty=3.,
                         extra_padding=previous['extra_padding'] + 3. * (age + elapsed))
            coast['id'] = coast['source_id'] = 0x30000000 + len(objects)
            self._advance(coast, elapsed + age)
            objects.append(coast)
        for obj, center in zip(candidates, centers):
            if np.count_nonzero(np.linalg.norm(centers - center, axis=1) < 2.) != 1:
                continue
            velocity = self._fit(center, stamp)
            if velocity is None:
                continue
            obj['velocity'] = velocity
            obj['velocity_uncertainty'] = 1.5
            retained.append((stamp, obj.copy()))
            self._advance(obj, age)
            obj['extra_padding'] += age * obj['velocity_uncertainty']
        self.confirmed = retained

    @staticmethod
    def _advance(obj, elapsed):
        shift = obj['velocity'] * elapsed
        obj['center'] = obj['center'].copy()
        obj['center'][:2] += shift
        if obj.get('polygon') is not None:
            obj['polygon'] = obj['polygon'] + shift

    def _fit(self, center, stamp):
        samples = [(0., center)]
        estimate = None
        for when, _, positions in reversed(list(self.history)[:-1]):
            elapsed = stamp - when
            interval = elapsed - samples[-1][0]
            if interval > .24:
                break
            predicted = center if estimate is None else center - estimate * elapsed
            radius = 36. * interval + .35 if estimate is None else .55 + 3. * interval
            matches = positions[np.linalg.norm(positions - predicted, axis=1) <= radius]
            if len(matches) > 1:
                return None
            if len(matches) == 1:
                samples.append((elapsed, matches[0]))
                estimate = (center - matches[0]) / elapsed
        if len(samples) < 4 or samples[-1][0] < .3:
            return None
        times = np.array([-elapsed for elapsed, _ in samples])
        points = np.array([point for _, point in samples])
        offsets = times - times.mean()
        velocity = offsets @ (points - points.mean(axis=0)) / (offsets @ offsets)
        residuals = points - points.mean(axis=0) - offsets[:, None] * velocity
        if not 12. <= np.linalg.norm(velocity) <= 36. or np.max(np.linalg.norm(residuals, axis=1)) > .4:
            return None
        return velocity
