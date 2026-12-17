"""Camera-only parking-marking candidates. No ROS, maps, or vehicle commands.

Ground coordinates use the saved pinhole calibration and a reference plane
(default z=0); they do not replace current measured mission calibration.
They are deliberately not approved parking goals or evidence of vacant space.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np


CAMERA_NAMES = {1: 'front_original', 5: 'front', 6: 'right', 7: 'left', 8: 'rear_mount'}


@dataclass
class CameraModel:
    name: str
    width: int
    height: int
    intrinsic: np.ndarray
    optical_to_vehicle: np.ndarray
    position: np.ndarray
    yaw: float

    def project(self, ground,ground_plane=None):
        points = np.asarray(ground, dtype=float).reshape(-1, 2)
        plane=np.zeros(3) if ground_plane is None else np.asarray(ground_plane,float)
        if plane.shape!=(3,) or not np.isfinite(plane).all():raise ValueError('Invalid camera ground reference')
        z=np.column_stack((points,np.ones(len(points))))@plane
        xyz = np.column_stack((points,z))
        optical = (xyz - self.position) @ self.optical_to_vehicle
        homogeneous = optical @ self.intrinsic.T
        with np.errstate(divide='ignore', invalid='ignore'):
            pixels = homogeneous[:, :2] / homogeneous[:, 2:]
        return pixels, optical[:, 2] > .05


def load_cameras(path):
    cameras = {}
    for c in json.loads(Path(path).read_text())['cameraList']:
        name = CAMERA_NAMES.get(c['m_SensorUniqueID'])
        if name is None:
            continue
        cc = c['cc']
        if cc.get('cameraType', 0) != 0 or any(abs(float(d)) > 1e-8 for d in cc.get('lensDistortion', [])):
            raise ValueError(f'{name}: only undistorted RGB pinhole cameras are supported')
        roll, pitch, yaw = np.deg2rad([float(c['rot'][k]) for k in ('roll', 'pitch', 'yaw')])
        cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        rotation = rz @ ry @ rx
        focal = float(cc['focalLengthpixel'])
        w, h = int(cc['cameraResWidth']), int(cc['cameraResHeight'])
        principal = cc['principalPoint']
        position = np.array([float(c['pos'][k]) for k in ('x', 'y', 'z')])
        if focal <= 0 or w < 1 or h < 1 or position[2] <= 0:
            raise ValueError(f'{name}: invalid ground-plane calibration')
        cameras[name] = CameraModel(name, w, h,
            np.array([[focal, 0, float(principal['x'])], [0, focal, float(principal['y'])], [0, 0, 1.]]),
            np.column_stack((-rotation[:, 1], -rotation[:, 2], rotation[:, 0])), position, float(yaw))
    if not cameras:
        raise ValueError('No supported cameras in sensor file')
    return cameras


class GroundView:
    """Per-camera yaw-aligned ground view, 4 cm/px, at most 12 m ahead."""
    resolution = .04
    width, height = 500, 300

    def __init__(self, camera,ground_plane=None):
        self.camera = camera
        self.plane=np.zeros(3) if ground_plane is None else np.asarray(ground_plane,float)
        if (self.plane.shape!=(3,) or not np.isfinite(self.plane).all() or
                np.linalg.norm(self.plane[:2])>math.tan(math.radians(12)) or
                camera.position[2]-np.r_[camera.position[:2],1.]@self.plane<.15):
            raise ValueError('Invalid camera ground reference')
        self.forward = np.array([math.cos(camera.yaw), math.sin(camera.yaw)])
        self.left = np.array([-math.sin(camera.yaw), math.cos(camera.yaw)])
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        world = self.to_ground(np.stack((u, v), axis=-1).reshape(-1, 2))
        pixels, front = self.project(world)
        valid = (front & np.isfinite(pixels).all(axis=1) & (pixels[:, 0] >= 1) &
                 (pixels[:, 0] < camera.width-1) & (pixels[:, 1] >= 1) &
                 (pixels[:, 1] < camera.height-1))
        self.valid = (valid.reshape(self.height, self.width).astype(np.uint8)*255)
        pixels[~valid] = -1
        self.map_x = pixels[:, 0].reshape(self.height, self.width).astype(np.float32)
        self.map_y = pixels[:, 1].reshape(self.height, self.width).astype(np.float32)
        # Track texture before BEV resampling stretches distant camera pixels.
        corners=np.array([[100.,100.],[400.,100.],[400.,250.],[100.,250.]])
        image_corners,_=self.project(self.to_ground(corners))
        self.image_to_bev=cv2.getPerspectiveTransform(image_corners.astype(np.float32),corners.astype(np.float32))

    def project(self,points):
        return self.camera.project(points,ground_plane=self.plane)

    def image_visibility(self,visible):
        return cv2.warpPerspective(visible,np.linalg.inv(self.image_to_bev),
            (self.camera.width,self.camera.height),flags=cv2.INTER_NEAREST)

    def to_ground(self, pixels):
        p = np.asarray(pixels)
        return (self.camera.position[:2] + (self.height-p[..., 1, None])*self.resolution*self.forward +
                (self.width/2-p[..., 0, None])*self.resolution*self.left)

    def to_pixels(self,ground):
        delta=np.asarray(ground)-self.camera.position[:2]
        return np.stack((self.width/2-delta@self.left/self.resolution,
            self.height-delta@self.forward/self.resolution),axis=-1)

    def warp(self, image,include_weak=False):
        if image.shape[:2] != (self.camera.height, self.camera.width):
            raise ValueError(f'{self.camera.name}: image resolution does not match sensor file')
        bev = cv2.remap(image, self.map_x, self.map_y, cv2.INTER_LINEAR)
        # White markings only: yellow hatched exclusion areas are not slot paint.
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 155), (179, 65, 255))
        # Absolute brightness alone floods sunlit asphalt. Keep paint that is
        # brighter than its local background, before perspective magnifies it.
        contrast = cv2.morphologyEx(hsv[:, :, 2], cv2.MORPH_TOPHAT,
                                    np.ones((31, 31), np.uint8))
        white[contrast < 25] = 0
        mask = cv2.remap(white, self.map_x, self.map_y, cv2.INTER_NEAREST)
        mask = cv2.bitwise_and(mask, self.valid)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if include_weak:
            weak=cv2.inRange(hsv,(0,0,70),(179,90,255));weak[contrast<12]=0
            weak=cv2.remap(weak,self.map_x,self.map_y,cv2.INTER_NEAREST)
            weak=cv2.bitwise_and(weak,self.valid)
            reliable=cv2.remap((hsv[:,:,2]>=60).astype(np.uint8)*255,self.map_x,self.map_y,cv2.INTER_NEAREST)
            return bev,mask,weak,cv2.bitwise_and(reliable,self.valid)
        return bev, mask


def _segments(mask, scale):
    lines = cv2.HoughLinesP(cv2.Canny(mask, 50, 150), 1, np.pi/180,
                           threshold=18, minLineLength=round(.9/scale), maxLineGap=round(.32/scale))
    if lines is None:
        return []
    raw = sorted((l.reshape(2, 2).astype(float) for l in lines[:, 0]),
                 key=lambda p: -np.linalg.norm(p[1]-p[0]))[:180]
    merged = []
    for p in raw:
        direction = p[1]-p[0]
        length = np.linalg.norm(direction)
        direction /= length
        found = False
        for i, q in enumerate(merged):
            d = q[1]-q[0]; d /= np.linalg.norm(d)
            normal = np.array([-d[1], d[0]])
            if abs(direction@d) < math.cos(math.radians(6)):
                continue
            if np.max(np.abs((p-q[0])@normal)) > .20/scale:
                continue
            pp, qq = p@d, q@d
            if max(pp.min(), qq.min())-min(pp.max(), qq.max()) > .36/scale:
                continue
            # Keep the longest supporting line's orientation to avoid accumulated angle drift.
            all_p = np.concatenate((p, q)); start = all_p@d
            mid = (np.mean(q, axis=0)@normal + np.mean(p, axis=0)@normal)/2
            merged[i] = np.array([start.min()*d+mid*normal, start.max()*d+mid*normal])
            found = True
            break
        if not found:
            merged.append(p)
    return sorted(merged, key=lambda p: -np.linalg.norm(p[1]-p[0]))[:80]


def marking_candidates(mask, resolution=.04, valid_mask=None):
    """Find U/box/parallelogram outlines from two sides and painted end lines.

    An angled end is intersected with each side independently. The unpainted
    fourth edge must agree with that observed skew; it is never forced square.
    """
    scale = resolution
    lines = _segments(mask, scale)
    supported = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    valid = np.full_like(mask,255) if valid_mask is None else valid_mask
    border_distance = cv2.distanceTransform(cv2.copyMakeBorder(valid,1,1,1,1,cv2.BORDER_CONSTANT,value=0),
                                            cv2.DIST_L2,3)[1:-1,1:-1]

    def clipped(point):
        x,y = np.rint(point).astype(int)
        return 0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and border_distance[y,x] <= 6

    def support(a, b):
        count = max(12, round(np.linalg.norm(b-a)))
        pts = np.rint(np.linspace(a, b, count)).astype(int)
        inside = ((pts[:, 0] >= 0) & (pts[:, 0] < mask.shape[1]) &
                  (pts[:, 1] >= 0) & (pts[:, 1] < mask.shape[0]))
        if not inside.all():
            return 0.
        return float(np.mean(supported[pts[:, 1], pts[:, 0]] > 0))

    candidates = []
    def consider(alo,ahi,blo,bhi,low,high,complete,direction,normal,an,bn,width):
        # The open end must have the same skew as the painted end. Two
        # unrelated lane-line tips cannot complete an arbitrary rectangle.
        if abs((bhi-ahi)-(blo-alo))*scale > .55:
            return
        depth = ((ahi-alo)+(bhi-blo))*.5*scale
        if not 2.4 <= depth <= 7.5 or min(ahi-alo,bhi-blo)*scale < 2.4 or not 1.15 <= depth/width <= 3.8:
            return
        points = np.array([alo*direction+an*normal, ahi*direction+an*normal,
                           bhi*direction+bn*normal, blo*direction+bn*normal])
        # Reject pairs spanning several bays, using the actual sloped ends
        # to measure the part of an interior separator inside this bay.
        separator = False
        for k in lines:
            kd = k[1]-k[0]; kl = np.linalg.norm(kd); kn = np.mean(k@normal)
            if kl*scale < depth*.65 or abs((kd/kl)@direction) < .98:
                continue
            if not min(an,bn)+.30/scale < kn < max(an,bn)-.30/scale:
                continue
            fraction = (kn-an)/(bn-an)
            inner_lo = alo+fraction*(blo-alo); inner_hi = ahi+fraction*(bhi-ahi)
            kt = np.sort(k@direction)
            if (min(inner_hi,kt[1])-max(inner_lo,kt[0]))*scale > depth*.6:
                separator = True; break
        if separator:
            return
        edge_scores = [support(points[0],points[1]), support(points[2],points[3])]
        if low:
            edge_scores.append(support(points[0],points[3]))
        if high:
            edge_scores.append(support(points[1],points[2]))
        if min(edge_scores) < .72:
            return
        interior = np.zeros_like(mask)
        cv2.fillConvexPoly(interior, np.rint(points).astype(np.int32), 255)
        interior = cv2.erode(interior, np.ones((11,11),np.uint8))
        if cv2.countNonZero(interior) < 100:
            return
        # Zebra crossings and filled markings have substantial white paint inside.
        fill = cv2.countNonZero(cv2.bitwise_and(mask,interior))/cv2.countNonZero(interior)
        if fill > .18:
            return
        center = points.mean(axis=0)
        if any(np.linalg.norm(center-c['polygon_bev'].mean(axis=0))*scale < .65 for c in candidates):
            return
        candidates.append(dict(polygon_bev=points, width_m=round(width,3),
            depth_m=round(depth,3), painted_edges=2+bool(low)+bool(high),
            extent_complete=complete,
            observed_edges=[True, bool(high), True, bool(low)],
            confidence=round(min(edge_scores)*(1-.5*fill),3)))

    for i, a in enumerate(lines):
        length = np.linalg.norm(a[1]-a[0])*scale
        if not 2.4 <= length <= 8.3:
            continue
        direction = (a[1]-a[0])/np.linalg.norm(a[1]-a[0])
        normal = np.array([-direction[1], direction[0]])
        for b in lines[i+1:]:
            bd = b[1]-b[0]; bl = np.linalg.norm(bd)
            if bl*scale < 2.4 or abs((bd/bl)@direction) < math.cos(math.radians(9)):
                continue
            an, bn = np.mean(a@normal), np.mean(b@normal)
            width = abs(an-bn)*scale
            if not 1.5 <= width <= 3.5:
                continue
            at, bt = np.sort(a@direction), np.sort(b@direction)
            depth = ((at[1]-at[0])+(bt[1]-bt[0]))*.5*scale
            if not 2.4 <= depth <= 8.3:
                continue
            bars = []
            for k in lines:
                kd = k[1]-k[0]; kl = np.linalg.norm(kd)
                # 30/45/60-degree end lines are valid too. Near-parallel lines
                # are not evidence for the end of a parking bay.
                if abs((kd/kl)@direction) > math.cos(math.radians(27)):
                    continue
                kn = np.sort(k@normal)
                overlap = (min(max(an,bn), kn[1])-max(min(an,bn), kn[0]))*scale
                if overlap < width*.68:
                    continue
                # Intersection coordinates along each long side. Averaging a
                # sloping bar's midpoint and projecting a rectangle loses bays.
                slope = float((kd@direction)/(kd@normal))
                t0 = float(k[0]@direction); n0 = float(k[0]@normal)
                ta, tb = t0+(an-n0)*slope, t0+(bn-n0)*slope
                if not (at[0]-.42/scale <= ta <= at[1]+.42/scale and
                        bt[0]-.42/scale <= tb <= bt[1]+.42/scale):
                    continue
                if support(ta*direction+an*normal,tb*direction+bn*normal) < .72:
                    continue
                if not any(max(abs(ta-u),abs(tb-v))*scale < .24 for u,v in bars):
                    bars.append((ta,tb))
            if not bars:
                continue
            bars.sort(key=lambda p: sum(p))
            # A shared side may continue beyond the end line of one bay.
            # Closed bays therefore use real end-line pairs, not side tips.
            hypotheses = [(u[0],v[0],u[1],v[1],True,True,True)
                          for u,v in zip(bars,bars[1:])]
            for ta,tb in bars:
                if max(abs(ta-at[0]),abs(tb-bt[0]))*scale <= .50:
                    hypotheses.append((ta,at[1],tb,bt[1],True,False,True))
                    if clipped(at[1]*direction+an*normal) or clipped(bt[1]*direction+bn*normal):
                        visible = min(at[1]-ta,bt[1]-tb)
                        hypotheses.append((ta,ta+visible,tb,tb+visible,True,False,False))
                if max(abs(ta-at[1]),abs(tb-bt[1]))*scale <= .50:
                    hypotheses.append((at[0],ta,bt[0],tb,False,True,True))
                    if clipped(at[0]*direction+an*normal) or clipped(bt[0]*direction+bn*normal):
                        visible = min(ta-at[0],tb-bt[0])
                        hypotheses.append((ta-visible,ta,tb-visible,tb,False,True,False))
            for alo,ahi,blo,bhi,low,high,complete in hypotheses:
                if complete and ((not low and (clipped(alo*direction+an*normal) or clipped(blo*direction+bn*normal))) or
                                 (not high and (clipped(ahi*direction+an*normal) or clipped(bhi*direction+bn*normal)))):
                    continue
                consider(alo,ahi,blo,bhi,low,high,complete,direction,normal,an,bn,width)
    return candidates


# Compatibility export for existing camera-only callers.
from .parking_tracking import EvidenceTracker
