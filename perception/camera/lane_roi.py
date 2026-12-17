"""Camera-1 input-mask settings and a nonblocking four-handle ROI editor."""
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np


def validate_polygon(points):
    points = np.asarray(points, dtype=np.float64)
    if (points.shape != (4, 2) or not np.isfinite(points).all()
            or (points < 0).any() or (points > 1).any()):
        raise ValueError('ROI needs four normalized points within the image')
    edges = np.roll(points, -1, axis=0) - points
    turns = edges[:, 0] * np.roll(edges[:, 1], -1) - edges[:, 1] * np.roll(edges[:, 0], -1)
    area = .5 * np.sum(points[:, 0] * np.roll(points[:, 1], -1)
                        - points[:, 1] * np.roll(points[:, 0], -1))
    if (turns <= 1e-6).any() or area < .001:
        raise ValueError('ROI must be a convex clockwise polygon with a usable area')
    return points.copy()


def profile_key(height, width):
    return f'{width / height:.6f}'


def load_profiles(path):
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if data.get('version') != 1 or data.get('camera_id') != 1 or not isinstance(data.get('profiles'), dict):
        raise ValueError('Expected Camera-1 ROI config version 1')
    profiles = {}
    for key, points in data['profiles'].items():
        if not np.isfinite(float(key)) or float(key) <= 0:
            raise ValueError('Invalid ROI image aspect ratio')
        profiles[key] = validate_polygon(points)
    return profiles


def save_profiles(path, profiles):
    data = dict(version=1, camera_id=1,
                profiles={key: validate_polygon(points).tolist() for key, points in profiles.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # An interrupted write must leave the previous usable ROI in place.
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class LaneRoiEditor:
    """Coordinates are in the displayed source image, before BEV projection."""
    def __init__(self):
        self.frame = None
        self.points = None
        self.default = None
        self.dragging = None
        self.before_drag = None
        self.pending = None
        self.enabled = True
        self.message = 'Drag a corner; S: save  R: reset  Q: quit'

    def set_frame(self, frame, points=None, default=None):
        self.frame = frame.copy()
        self.enabled = True
        if points is not None:
            self.points = validate_polygon(points)
            self.default = validate_polygon(default)
            self.dragging = None
            self.pending = None

    def mouse(self, event, x, y, flags, userdata=None):
        if not self.enabled or self.frame is None or self.points is None:
            return
        height, width = self.frame.shape[:2]
        scale = np.array([width - 1, height - 1])
        if event == cv2.EVENT_LBUTTONDOWN:
            distances = np.linalg.norm(self.points * scale - [x, y], axis=1)
            closest = int(np.argmin(distances))
            if distances[closest] <= max(18, min(height, width) * .045):
                self.before_drag = self.points.copy()
                self.dragging = closest
        if event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP) and self.dragging is not None:
            self.points[self.dragging] = np.clip(np.array([x, y]) / scale, 0, 1)
            if event == cv2.EVENT_LBUTTONUP:
                try:
                    self.pending = validate_polygon(self.points)
                    self.message = 'Applied to lane detection. S: save'
                except ValueError:
                    self.points = self.before_drag
                    self.message = 'Invalid shape: corners must not cross'
                self.dragging = None

    def reset(self):
        if self.default is not None:
            self.points = self.default.copy()
            self.pending = self.points.copy()
            self.dragging = None
            self.message = 'Default ROI applied. S: save'

    def suspend(self):
        self.enabled = False
        if self.dragging is not None:
            self.points = self.before_drag
            self.dragging = None

    def take_pending(self):
        pending, self.pending = self.pending, None
        return pending

    def render(self):
        if self.frame is None:
            return None
        result = self.frame.copy()
        h, w = result.shape[:2]
        pixels = np.rint(self.points * [w - 1, h - 1]).astype(np.int32)
        layer = result.copy()
        cv2.fillPoly(layer, [pixels], (0, 120, 0))
        result = cv2.addWeighted(result, .83, layer, .17, 0)
        cv2.polylines(result, [pixels], True, (0, 255, 0), 2, cv2.LINE_AA)
        for index, (x, y) in enumerate(pixels):
            cv2.circle(result, (int(x), int(y)), 9, (0, 200, 255), -1, cv2.LINE_AA)
            label = f'{index+1}: {x},{y}'
            cv2.putText(result, label, (max(0, min(int(x)+12, w-150)), max(20, int(y)-12)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.rectangle(result, (0, 0), (w, 65), (25, 25, 25), -1)
        for index, label in enumerate(('CAMERA 1 - ROI: drag yellow handles', self.message)):
            cv2.putText(result, label, (10, 24 + index*26), cv2.FONT_HERSHEY_SIMPLEX,
                        .5, (255, 255, 255), 1, cv2.LINE_AA)
        return result
