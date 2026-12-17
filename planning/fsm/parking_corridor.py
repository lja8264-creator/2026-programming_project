"""One-way aisle centerline from the user-confirmed top-down parking layout."""
import json
import math
from pathlib import Path
import numpy as np
import cv2
from .parking_planner import ParkingPath,integrate,wrap
from .parking_entry import forward_entry_path
from .parking_grid import ParkingGrid


class ParkingCorridor:
    def __init__(self,path):
        data=json.loads(Path(path).read_text());h=np.array(data['pixel_to_world'])
        # Main lot only: exclude the outer public road and the eastern wing.
        # Conservative manual curb trace from the same user top-down image.
        boundary=np.array([[40,45],[175,45],[175,15],[525,15],[525,575],[40,575]],float)
        transformed=np.column_stack((boundary,np.ones(len(boundary))))@h.T
        self.boundary=transformed[:,:2]/transformed[:,2:]
        def world(pixels):
            p=np.column_stack((pixels,np.ones(len(pixels))))@h.T
            return p[:,:2]/p[:,2:]
        self.middle_junction=world(np.array([[180,240]],float))[0]
        # Connected aisles only, including the aprons at bay mouths. Painted
        # spaces are subtracted below, even if the sensor says they are empty.
        self.aisles=[world(p) for p in [
            [[40,45],[525,45],[525,125],[40,125]],
            [[120,90],[235,90],[235,515],[120,515]],
            [[420,90],[525,90],[525,515],[420,515]],
            [[220,205],[435,205],[435,281],[220,281]],
            [[120,410],[525,410],[525,515],[120,515]],
        ]]
        self.excluded=[(str(b['id']),np.array(b['polygon'])) for b in data['selectable_bays']]
        self.excluded += [(s['name'],np.array(s['polygon'])) for s in data['special_spaces']]
        self.excluded += [('painted_block_'+str(i),world(p)) for i,p in enumerate([
            [[180,20],[508,22],[508,49],[180,45]],
            [[64,126],[123,126],[122,237],[63,237]],
            [[60,262],[121,262],[120,407],[59,407]],
            [[58,424],[120,424],[119,457],[58,457]],
            [[57,475],[119,475],[119,534],[57,534]],
            [[219,513],[375,513],[375,573],[219,573]],
            [[223,280],[414,280],[414,353],[223,353]],
            [[278,143],[313,192],[305,198],[272,150]],
        ])]
        # Clockwise circulation: north aisle -> east -> south -> west.
        pixels=np.array([[65,75],[180,75],[475,75],[475,465],[180,465],[180,245],[475,245],
                         [475,465],[180,465],[180,245],[475,245]],float)
        self.legacy_north_terminal=np.r_[world(np.array([[475,75]],float))[0],0.]
        homogeneous=np.column_stack((pixels,np.ones(len(pixels))))@h.T
        anchors=homogeneous[:,:2]/homogeneous[:,2:];points=[anchors[0]]
        def straight(end):
            start=points[-1];count=max(1,math.ceil(np.linalg.norm(end-start)/.1))
            points.extend(np.linspace(start,end,count+1)[1:])
        for i in range(1,len(anchors)-1):
            incoming=anchors[i]-anchors[i-1];outgoing=anchors[i+1]-anchors[i]
            a=incoming/np.linalg.norm(incoming);b=outgoing/np.linalg.norm(outgoing)
            if a@b>.995:straight(anchors[i]);continue
            length=min(8.,np.linalg.norm(incoming)/3,np.linalg.norm(outgoing)/3)
            start=anchors[i]-a*length;end=anchors[i]+b*length
            straight(start)
            for t in np.linspace(0,1,math.ceil(length*2/.08)+1)[1:]:
                points.append((1-t)**2*start+2*(1-t)*t*anchors[i]+t*t*end)
        straight(anchors[-1]);self.xy=np.array(points)
        heading=np.arctan2(np.gradient(self.xy[:,1]),np.gradient(self.xy[:,0]))
        self.poses=np.column_stack((self.xy,heading));self.station=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.xy,axis=0),axis=1))]
        self.index=0;self.lateral_offset=0.
        self.legacy_north_terminal[2]=self.poses[0,2]
        # Discard the repeated terminal north aisle when locating a new run.
        self.primary_end=int(np.searchsorted(self.station,self.station[-1]-23.))

    def reset(self):self.index=0;self.lateral_offset=0.

    def parking_aisle_heading(self,target):
        """Use the aisle at the bay mouth, not the nearest outer-loop leg."""
        identifier=target.get('map_bay_id','')
        if identifier.startswith('angled_'):
            number=int(identifier.split('_')[-1])
            east=self.poses[0,2]
            return float(east if number<=6 else wrap(east+math.pi))
        return float(self.poses[self.locate(np.r_[target['entrance'],target['goal'][2]]),2])

    def target_approach_ready(self,target,pose):
        goal=target['goal'];outward=np.array([math.cos(goal[2]),math.sin(goal[2])])
        depth=float((pose[:2]-goal[:2])@outward)
        mouth_depth=float((target['entrance']-goal[:2])@outward)
        heading=abs(wrap(pose[2]-self.parking_aisle_heading(target)))
        return (depth>=mouth_depth-.2 and heading<math.radians(35) and
                np.linalg.norm(pose[:2]-target['entrance'])<=12.)

    def target_alignment_zone(self,target,pose):
        goal=target['goal'];outward=np.array([math.cos(goal[2]),math.sin(goal[2])])
        delta=pose[:2]-goal[:2];depth=float(delta@outward)
        lateral=abs(float(delta@np.array([-outward[1],outward[0]])))
        return (-.5<=depth<=np.linalg.norm(target['entrance']-goal[:2])+1. and lateral<1. and
                abs(wrap(pose[2]-goal[2]))<math.radians(25))

    def allow_existing_overlap(self,grid,target,pose,vehicle):
        """Withdraw from an existing thin marking overlap, never add new area.

        Actual sensor obstacles/unknown remain blocked. Only the car's CURRENT
        footprint can be retained as recovery space near its locked bay.
        """
        if target.get('recovery_polygon') is not None or not self.target_alignment_zone(target,pose):return
        footprint=vehicle.footprint(pose)
        if not grid.pose_clear(pose,vehicle):return
        if not all(cv2.pointPolygonTest(self.boundary.astype(np.float32),tuple(p),False)>=0 for p in footprint):return
        restricted=self.maneuver_grid(grid,target)
        if restricted.pose_clear(pose,vehicle):return
        cells,inside=restricted.polygon_cells(footprint)
        if cells is not None and np.mean(cells[inside]!=0)<=.08:target['recovery_polygon']=footprint.copy()

    def locate(self,pose):
        """Choose the first compatible pass where the closed loop overlaps.

        A global argmin can select the repeated final north aisle, causing
        exploration to stop at the end before making even one full lap.
        """
        distance=np.linalg.norm(self.xy[:self.primary_end]-pose[:2],axis=1)
        angle=np.abs((self.poses[:self.primary_end,2]-pose[2]+np.pi)%(2*np.pi)-np.pi)
        compatible=np.flatnonzero((distance<=distance.min()+.25)&(angle<np.deg2rad(60)))
        return int(compatible[0]) if len(compatible) else int(np.argmin(distance))

    def aisle_recovery(self,pose,grid,vehicle):
        """Back up on the same north aisle if the old route overshot its turn."""
        terminal=self.legacy_north_terminal
        if np.linalg.norm(pose[:2]-terminal[:2])>2.:return None
        if abs(wrap(pose[2]-terminal[2]))>np.deg2rad(15):return None
        distance=-6.
        steering=math.atan(vehicle.wheelbase*wrap(terminal[2]-pose[2])/distance)
        if abs(steering)>vehicle.max_steer:return None
        poses=np.vstack((pose,integrate(pose,steering,distance,vehicle.wheelbase)))
        allowed=self.maneuver_grid(grid)
        if not allowed.sweep_clear(poses,vehicle):return None
        return ParkingPath(poses,-np.ones(len(poses),int),6.,False)

    def reverse_setup_pose(self,target,pose):
        """Pass the bay mouth along this aisle before beginning reverse entry."""
        nearest=self.index+int(np.argmin(np.linalg.norm(self.xy[self.index:]-pose[:2],axis=1)))
        # Work only on the approaching local aisle, not another loop or row.
        lo=max(0,nearest-100);hi=min(len(self.xy),nearest+200)
        mouth=lo+int(np.argmin(np.linalg.norm(self.xy[lo:hi]-target['entrance'],axis=1)))
        station=self.station[mouth]+3.
        if self.station[nearest]>=station-.3:return None
        if station-self.station[nearest]>12.:return None
        index=min(len(self.poses)-1,int(np.searchsorted(self.station,station)))
        return self.poses[index].copy()

    def reverse_setup_path(self,pose,goal,grid,vehicle):
        # Only the aisle is open during preparation, never other parking bays.
        allowed=self.maneuver_grid(grid)
        path=forward_entry_path(pose,goal[:2],goal[2],allowed,vehicle,max_gap=15.,inside_m=0.)
        if path is not None:path.complete=False
        return path

    def maneuver_grid(self,grid,target=None):
        """Only aisles plus the locked target; all other bays stay forbidden."""
        restricted=grid.within_boundary(self.boundary)
        allowed=np.zeros(grid.data.shape,np.uint8)
        polygons=list(self.aisles)
        target_id=None
        if target is not None:
            target_id=target.get('map_bay_id',target['id'].removeprefix('traced:'))
            polygons.append(np.asarray(target['corners']))
        for p in polygons:cv2.fillPoly(allowed,[grid.pixels(p)],1)
        forbidden=np.zeros_like(allowed)
        for identifier,p in self.excluded:
            if identifier!=target_id:cv2.fillPoly(forbidden,[grid.pixels(p)],1)
        restricted.data[(allowed==0)|(forbidden>0)]=100
        if target is not None and target.get('recovery_polygon') is not None:
            recovery=np.zeros_like(allowed);cv2.fillPoly(recovery,[grid.pixels(target['recovery_polygon'])],1)
            restricted.data[(recovery>0)&(grid.data==0)]=0
        restricted.map_source=grid
        restricted.map_check=lambda polygon:self.polygon_allowed(polygon,target)
        return restricted

    def polygon_allowed(self,polygon,target):
        """Resolve only sub-cell map boundaries at 1 cm, never sensor cells."""
        polygon=np.asarray(polygon,np.float32)
        if target is not None and all(cv2.pointPolygonTest(np.asarray(target['corners'],np.float32),tuple(p),False)>=0 for p in polygon):
            target_id=target.get('map_bay_id',target['id'].removeprefix('traced:'))
            overlaps=False
            for identifier,other in self.excluded:
                if identifier==target_id:continue
                area,_=cv2.intersectConvexConvex(cv2.convexHull(polygon),cv2.convexHull(np.asarray(other,np.float32)))
                if area>1e-5:overlaps=True;break
            if not overlaps:return True
        origin=polygon.min(0)-.02;size=np.ceil((polygon.max(0)-origin)/.01).astype(int)+3
        if np.any(size>1000):return False
        shape=(size[1],size[0]);allow=np.zeros(shape,np.uint8);body=np.zeros(shape,np.uint8)
        pixels=lambda p:np.rint((np.asarray(p)-origin)/.01).astype(np.int32)
        for p in self.aisles+([] if target is None else [target['corners']]):cv2.fillPoly(allow,[pixels(p)],1)
        target_id=None if target is None else target.get('map_bay_id',target['id'].removeprefix('traced:'))
        for identifier,p in self.excluded:
            if identifier!=target_id:cv2.fillPoly(allow,[pixels(p)],0)
        if target is not None and target.get('recovery_polygon') is not None:cv2.fillPoly(allow,[pixels(target['recovery_polygon'])],1)
        cv2.fillConvexPoly(body,pixels(polygon),1)
        return not np.any((body>0)&(allow==0))

    def window(self,pose,grid,vehicle,length=8.,allow_adjust=False):
        if self.index>=len(self.poses)-80:self.index=self.locate(pose)
        end=int(np.searchsorted(self.station,self.station[self.index]+12.,side='right'))
        distances=np.linalg.norm(self.xy[self.index:end]-pose[:2],axis=1)
        nearest=self.index+int(np.argmin(distances))
        if distances.min()>3.:return None
        self.index=nearest
        # Joining a nearby centreline in just 4 m can exceed the reserved
        # steering limit. Lengthen this one join from pose error, rather than
        # generating lateral alternatives or using neighbouring parking bays.
        heading_error=abs((pose[2]-self.poses[nearest,2]+math.pi)%(2*math.pi)-math.pi)
        join_distance=min(9.,4.+2.*float(distances.min())+vehicle.wheelbase*heading_error)
        anchor=min(len(self.poses)-1,int(np.searchsorted(self.station,self.station[nearest]+join_distance)))
        tail_end=min(len(self.poses),int(np.searchsorted(self.station,self.station[nearest]+max(length,join_distance+2.)))+1)
        if anchor>=len(self.poses)-2:return None
        # A single fixed aisle route. No lateral candidate paths or free-space
        # alternatives; a blocked or unobserved centreline causes a stop.
        # Geometry may extend beyond visibility, but the executable result below
        # is cut at the first non-free footprint. Never free the input grid.
        geometry=ParkingGrid(np.where(grid.data<0,0,grid.data),grid.origin,grid.resolution,grid.stamp,grid.map_id,grid.frame)
        join=forward_entry_path(pose,self.poses[anchor,:2],self.poses[anchor,2],geometry,vehicle,max_gap=12.,inside_m=0.)
        if join is None and allow_adjust:
            map_only=self.maneuver_grid(ParkingGrid(np.zeros_like(grid.data),grid.origin,grid.resolution,grid.stamp,grid.map_id,grid.frame))
            join=forward_entry_path(pose,self.poses[anchor,:2],self.poses[anchor,2],map_only,vehicle,max_gap=12.,inside_m=0.)
        if join is None:return None
        poses=np.vstack((join.poses,self.poses[anchor+1:tail_end]))
        if allow_adjust and not geometry.sweep_clear(poses,vehicle):
            from .parking_trajectory import smooth_forward_aisle
            corrected=smooth_forward_aisle(poses,geometry,vehicle,max_seconds=.25)
            if corrected is not None:poses=corrected
        end=0
        for i in range(len(poses)):
            if not grid.sweep_clear(poses[max(0,i-1):i+1],vehicle):break
            end=i+1
        poses=poses[:end]
        if len(poses)<2 or np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum()<1.5:return None
        return ParkingPath(poses,np.ones(len(poses),int),float(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1).sum()))
