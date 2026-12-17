"""MGeo parking AREAS may contain multiple angled bays, not single rectangles."""
import json
from pathlib import Path
import cv2
import numpy as np


class MappedParkingAreas:
    def __init__(self,path,map_id=1,frame='mgeo_local'):
        self.map_id=map_id;self.frame=frame;self.regions=[]
        for row in json.loads(Path(path).read_text()):
            polygon=np.asarray(row['points'],float)
            if (polygon.ndim!=2 or polygon.shape[1]!=3 or len(polygon)<3 or
                    not np.isfinite(polygon).all()):raise ValueError('Invalid mapped parking area')
            if np.linalg.norm(polygon[0,:2]-polygon[-1,:2])<1e-5:polygon=polygon[:-1]
            if len(polygon)<3:raise ValueError('Invalid mapped parking area')
            self.regions.append((str(row['idx']),polygon[:,:2].astype(np.float32)))

    def reset(self):pass

    def containing_region(self,corners,map_id,frame):
        if (map_id,frame)!=(self.map_id,self.frame):return None
        corners=np.asarray(corners,float)
        if corners.shape!=(4,2) or not np.isfinite(corners).all():return None
        # Intersect a rasterized bay with the original polygon, including
        # its interior. Corner-only tests can bridge concave exclusion areas.
        for identifier,polygon in self.regions:
            if not all(cv2.pointPolygonTest(polygon,tuple(p),False)>=0 for p in corners):continue
            resolution=.05;origin=corners.min(axis=0)-resolution
            size=np.ceil((corners.max(axis=0)-origin)/resolution).astype(int)+2
            if np.any(size>400):continue
            area=np.zeros((size[1],size[0]),np.uint8);bay=np.zeros_like(area)
            cv2.fillPoly(area,[np.rint((polygon-origin)/resolution).astype(np.int32)],255)
            cv2.fillConvexPoly(bay,np.rint((corners-origin)/resolution).astype(np.int32),255)
            if not np.any((bay>0)&(area==0)):return identifier
        return None

    def filter_candidates(self,candidates,map_id,frame):
        result=[]
        for candidate in candidates:
            identifier=self.containing_region(candidate['corners'],map_id,frame)
            if identifier is not None:
                result.append(dict(candidate,map_area_id=identifier,source='CAMERA_BAY_INSIDE_MAPPED_AREA'))
        return result


class TracedParkingBays:
    """User-confirmed top-down standard bays; no occupancy inferred from the map."""
    def __init__(self,path,frame='mgeo_local'):
        data=json.loads(Path(path).read_text())
        if data.get('frame_id')!=frame or data.get('map_id')!=1:
            raise ValueError('Traced parking layout frame/map mismatch')
        self.frame=frame;self.map_id=1;self.bays=[];self.evidence={}
        self.reserved=[np.array(s['polygon']) for s in data.get('special_spaces',[])]
        self.entrance_edges={str(b['id']):b.get('entrance_edge') for b in data.get('selectable_bays',[])}
        for bay in data.get('selectable_bays',[]):
            if bay.get('kind')!='standard_angled':continue
            polygon=np.asarray(bay['polygon'],float)
            if polygon.shape!=(4,2) or not np.isfinite(polygon).all():raise ValueError('Invalid traced bay')
            self.bays.append((str(bay['id']),polygon))

    def reset(self):self.evidence.clear()

    def restore_camera_target(self,status,vehicle,pose,now):
        """Carry a previously camera-confirmed target through a code restart."""
        from .parking_planner import slot_goals
        if (not 0<=now-status.get('stamp_sec',0)<=1800 or
                status.get('search',{}).get('strategy')!='CAMERA_MARKINGS_AND_VISUAL_OCCUPANCY'):
            return None
        # A measured temporal bay must be re-observed after a restart; the
        # registry cannot substitute its dimensions for those measured edges.
        if status.get('selected_slot_source')=='CAMERA_TEMPORAL_MEASURED_BAY':return None
        selected=status.get('selected_slot','')
        if not selected or not selected.startswith('camera:'):return None
        identifier=selected.removeprefix('camera:')
        for name,polygon in self.bays:
            if name!=identifier or np.linalg.norm(polygon.mean(0)-pose[:2])>20.:continue
            edges=[True]*4
            if self.entrance_edges.get(name) is not None:edges[self.entrance_edges[name]]=False
            goals=slot_goals(polygon,edges,vehicle,pose)
            if not goals:return None
            goal,entrance=goals[0]
            return dict(id=selected,map_bay_id=name,corners=polygon.copy(),goal=goal,entrance=entrance,
                observed_stamp=status['stamp_sec'],source='CAMERA_CONFIRMED_REGISTERED_BAY',
                restored_previous_camera_target=True)
        return None

    def associate_camera_candidates(self,candidates):
        """Use the registry only to exclude reserved/non-bay paint, not detect."""
        from .parking_selection import polygon_overlap
        result=[]
        for candidate in candidates:
            scores=[(polygon_overlap(candidate['corners'],p),identifier) for identifier,p in self.bays]
            if scores:
                score,identifier=max(scores)
                if score>=.5:result.append(dict(candidate,map_bay_id=identifier))
        return result

    def camera_targets(self,observations,vehicle,pose,now):
        """Latch camera evidence to the surveyed bay, correcting perspective
        underestimates only when position, orientation and overlap agree.
        No camera evidence means no target, regardless of mapped empty space.
        """
        from .parking_selection import polygon_overlap
        from .parking_planner import slot_goals,wrap
        result=[];reasons=set()
        for observation in observations:
            if not observation['confirmed'] or not observation.get('complete') or not 0<=now-observation['stamp']<=.5:continue
            temporal=observation.get('evidence_source')=='TEMPORAL_OBSERVED_PAINT'
            if temporal and (not observation.get('temporal_verified') or (observation.get('coverage_fraction') or 0)<.98):
                reasons.add('WAIT_COMPLETE_TEMPORAL_BOUNDARIES');continue
            if observation.get('occupancy')!='VISUALLY_CLEAR' or observation.get('occupancy_source') not in ('CAMERA_OBJECT_DETECTOR','CAMERA_TEMPORAL_OBJECT_EVIDENCE'):
                reasons.add('WAIT_CAMERA_CLEAR_SLOT');continue
            seen=np.asarray(observation['corners'],np.float32)
            if observation.get('confidence',0)<.72:continue
            scores=[(polygon_overlap(seen,p),identifier,p) for identifier,p in self.bays]
            if not scores:continue
            score,identifier,polygon=max(scores,key=lambda row:row[0])
            reserved=max((polygon_overlap(seen,p) for p in self.reserved),default=0.)
            axis=(seen[1]-seen[0])+(seen[2]-seen[3]);reference=(polygon[1]-polygon[0])+(polygon[2]-polygon[3])
            angle=abs(wrap(np.arctan2(axis[1],axis[0])-np.arctan2(reference[1],reference[0])))
            angle=min(angle,abs(np.pi-angle))
            if (score<.35 or reserved>=score or angle>np.deg2rad(15) or
                    np.linalg.norm(seen.mean(0)-polygon.mean(0))>1.5):
                reasons.add('CAMERA_BAY_REGISTRATION_UNCERTAIN');continue
            measured=seen.astype(float) if temporal else polygon
            edges=[True]*4
            if not temporal and self.entrance_edges.get(identifier) is not None:edges[self.entrance_edges[identifier]]=False
            goals=slot_goals(measured,edges,vehicle,pose)
            if temporal and goals:
                edge=self.entrance_edges.get(identifier)
                if edge is not None:
                    mouth=(polygon[edge]+polygon[(edge+1)%4])/2
                    goals=[min(goals,key=lambda row:np.linalg.norm(row[1]-mouth))]
                    if np.linalg.norm(goals[0][1]-mouth)>1.5:reasons.add('CAMERA_MOUTH_REGISTRATION_UNCERTAIN');continue
            if not goals:reasons.add('REGISTERED_BAY_TOO_SMALL');continue
            for goal,entrance in goals:
                result.append(dict(id='camera:'+identifier,map_bay_id=identifier,corners=measured.copy(),
                    observed_corners=seen.copy(),goal=goal,entrance=entrance,observed_stamp=observation['stamp'],
                    distance=float(np.linalg.norm(entrance-pose[:2])),camera_observation_id=observation['id'],
                    source='CAMERA_TEMPORAL_MEASURED_BAY' if temporal else 'CAMERA_CONFIRMED_REGISTERED_BAY'))
        return sorted(result,key=lambda c:c['distance']),sorted(reasons)

    def candidates(self,grid,pose,vehicle,now):
        from .parking_planner import slot_goals
        if not grid.fresh(now,self.map_id,self.frame):return []
        result=[]
        for identifier,polygon in self.bays:
            if not grid.polygon_clear(polygon):self.evidence.pop(identifier,None);continue
            old=self.evidence.get(identifier)
            if old is None or not 0<=grid.stamp-old[0]<=.8:hits=1
            else:hits=old[1]+int(grid.stamp>old[0])
            self.evidence[identifier]=(grid.stamp,hits)
            if hits<3:continue
            for goal,entrance in slot_goals(polygon,[True]*4,vehicle,pose):
                if grid.pose_clear(goal,vehicle):
                    result.append(dict(id='traced:'+identifier,corners=polygon.copy(),goal=goal,entrance=entrance,
                        distance=float(np.linalg.norm(entrance-pose[:2])),observed_stamp=grid.stamp,
                        source='USER_CONFIRMED_STANDARD_ANGLED_BAY'))
        return sorted(result,key=lambda c:c['distance'])
