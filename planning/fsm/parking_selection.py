"""Nearest observed marking preview, separate from a parkable target."""
import math
import cv2
import numpy as np


def visual_slot_occupancy(polygon,detections,image_shape):
    """Image-only evidence, not a guarantee that an object-free bay is empty."""
    p=np.asarray(polygon,np.float32);height,width=image_shape[:2]
    if (p.shape!=(4,2) or not np.isfinite(p).all() or cv2.contourArea(p)<500 or
            np.any(p[:,0]<2) or np.any(p[:,0]>=width-2) or np.any(p[:,1]<2) or np.any(p[:,1]>=height-2)):
        return 'UNKNOWN'
    area=max(1.,cv2.contourArea(p))
    for x1,y1,x2,y2 in detections:
        box=np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],np.float32)
        overlap,_=cv2.intersectConvexConvex(cv2.convexHull(p),box)
        if overlap/area>.08 or cv2.pointPolygonTest(p,((x1+x2)/2,y2),False)>=0:return 'OCCUPIED'
    return 'VISUALLY_CLEAR'


def polygon_overlap(a,b):
    try:
        a=cv2.convexHull(np.asarray(a,np.float32)).reshape(-1,2)
        b=cv2.convexHull(np.asarray(b,np.float32)).reshape(-1,2)
        area,_=cv2.intersectConvexConvex(a,b)
        return float(area)/max(1e-6,cv2.contourArea(a)+cv2.contourArea(b)-area)
    except (ValueError,cv2.error):
        return 0.


class NearestSlotSelector:
    """Rank fresh complete markings; keep a preview stable across small noise.

    UNKNOWN occupancy can be previewed but is never a parking authorization.
    Distance is to the estimated bay center from the sensor-config vehicle
    origin. An approach/collision planner must rank reachable FREE bays later.
    """
    def __init__(self,switch_margin_m=.5,switch_observations=3):
        self.margin=switch_margin_m;self.switch_observations=switch_observations
        self.reset()

    def reset(self):
        self.selected=None;self.challenger=None;self.challenger_hits=0
        self.challenger_stamp=None;self.last_now=None

    def update(self,slots,now):
        if not math.isfinite(now):
            self.reset();return self.empty()
        if self.last_now is not None and now<self.last_now:
            self.reset()
        self.last_now=now
        candidates=[]
        for s in slots:
            try:
                center=np.asarray(s['center_ground_estimate_m'],float)
                corners=np.asarray(s['corners_ground_estimate_m'],float)
                age=now-float(s['input_stamp_sec'])
                confidence=float(s['confidence'])
                if (s['state']!='MARKING_CONFIRMED' or not s.get('extent_complete',False) or
                        s['occupancy']=='OCCUPIED' or not 0<=age<=.6 or
                        center.shape!=(2,) or corners.shape!=(4,2) or
                        not np.isfinite(center).all() or not np.isfinite(corners).all() or
                        not math.isfinite(confidence) or confidence<.72 or
                        cv2.contourArea(cv2.convexHull(corners.astype(np.float32)))<1.):
                    continue
                c=dict(s,distance_estimate_m=float(np.linalg.norm(center)))
            except (KeyError,ValueError,TypeError):
                continue
            candidates.append(c)
        candidates.sort(key=lambda c:(c['distance_estimate_m'],c['id']))
        # Same bay seen by several cameras must not compete with itself.
        unique=[]
        for c in candidates:
            if any(polygon_overlap(c['corners_ground_estimate_m'],u['corners_ground_estimate_m'])>.55 for u in unique):
                continue
            unique.append(c)
        if not unique:
            self.selected=None;self.challenger=None;self.challenger_hits=0
            return self.empty()
        nearest=unique[0];current=None
        if self.selected is not None:
            current=next((c for c in candidates if c['id']==self.selected['id']),None)
            if current is None:
                current=next((c for c in candidates if polygon_overlap(c['corners_ground_estimate_m'],self.selected['corners_ground_estimate_m'])>.55),None)
        if current is None:
            current=nearest;self.challenger=None;self.challenger_hits=0
        elif (nearest['id']!=current['id'] and
                polygon_overlap(nearest['corners_ground_estimate_m'],current['corners_ground_estimate_m'])<=.55 and
                nearest['distance_estimate_m']+self.margin<current['distance_estimate_m']):
            if self.challenger!=nearest['id']:
                self.challenger=nearest['id'];self.challenger_hits=0;self.challenger_stamp=None
            if self.challenger_stamp!=nearest['input_stamp_sec']:
                self.challenger_hits+=1;self.challenger_stamp=nearest['input_stamp_sec']
            if self.challenger_hits>=self.switch_observations:
                current=nearest;self.challenger=None;self.challenger_hits=0
        else:
            self.challenger=None;self.challenger_hits=0
        self.selected=current
        return dict(schema_version=1,status='PREVIEW_ONLY',
            ranking_metric='estimated_slot_center_distance_from_sensor_config_vehicle_origin',
            nearest_observed=nearest,selected_preview=current,unique_candidates=len(unique),
            parkable_target=None,ready_for_parking=False,
            blocking_reasons=['OCCUPANCY_NOT_VERIFIED','GROUND_CALIBRATION_NOT_VERIFIED',
                              'ENTRY_AND_COLLISION_FREE_PATH_NOT_VERIFIED'])

    @staticmethod
    def empty():
        return dict(schema_version=1,status='NO_FRESH_COMPLETE_MARKING',nearest_observed=None,
            selected_preview=None,unique_candidates=0,parkable_target=None,ready_for_parking=False,
            blocking_reasons=['NO_FRESH_COMPLETE_MARKING'])
