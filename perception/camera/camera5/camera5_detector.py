"""Camera-5 road pixels: exclude ego body and local illumination patches."""
import cv2
import copy
import numpy as np
from far_detector import FarLaneDetector
from bev_display import camera5_road_visibility


class Camera5LaneDetector(FarLaneDetector):
    tracking_fields=('previous','missed','pending','confirmations','lane_width','invalid_pair')

    def search(self,binary):
        # A bump or a lighting edge can move paint outside yesterday's search
        # windows. Retry the SAME observed pixels without those window priors;
        # retain all geometry/jump tests and distinct-frame acquisition checks.
        before={key:copy.deepcopy(getattr(self,key))for key in self.tracking_fields}
        fits,debug=super().search(binary)
        if all(fit is not None for fit in fits):
            self.recovery=None
            return fits,debug
        if not any(value is not None for value in before['previous']):return fits,debug
        after={key:copy.deepcopy(getattr(self,key))for key in self.tracking_fields}
        scanner=FarLaneDetector(projection=self.projection)
        scanner.validate_fits=lambda raw,height,width:raw
        raw,fresh_debug=scanner.search(binary)
        for key,value in before.items():setattr(self,key,copy.deepcopy(value))
        checked=self.validate_fits(raw,*binary.shape)
        if all(fit is not None for fit in checked):
            self.recovery=None
            return checked,fresh_debug
        # If a prior is genuinely obsolete, a separate acquisition still has
        # to observe a valid pair on three distinct image calls before adoption.
        recovery=getattr(self,'recovery',None)
        if recovery is None:
            recovery=FarLaneDetector(projection=self.projection);self.recovery=recovery
        reacquired=recovery.validate_fits(raw,*binary.shape)
        if all(fit is not None for fit in reacquired):
            for key in self.tracking_fields:setattr(self,key,copy.deepcopy(getattr(recovery,key)))
            self.recovery=None
            return reacquired,fresh_debug
        for key,value in after.items():setattr(self,key,value)
        return fits,debug

    def color_masks(self,frame,roi=None):
        height,width=self.projection._shape
        visible=camera5_road_visibility((height,width),self.projection.camera)[height-frame.shape[0]:]
        valid=visible if roi is None else cv2.bitwise_and(visible,roi)
        white,yellow=FarLaneDetector.color_masks(frame,valid)
        # At the tunnel exit a sunlit pavement triangle joins the white line.
        # Remove the broad lighting patch BEFORE connected-component filtering
        # so the actual line is not rejected as an arrow/large painted area.
        hsv=cv2.cvtColor(cv2.GaussianBlur(frame,(3,3),0),cv2.COLOR_BGR2HSV)
        value=hsv[:,:,2]
        kernel=np.ones((max(5,round(width*15/1920)),max(13,round(width*41/1920))),np.uint8)
        contrast=cv2.morphologyEx(value,cv2.MORPH_TOPHAT,kernel)
        # Sunlit cream-white paint can be below the old absolute V=220
        # threshold. Its narrow local contrast is still clear. Add that
        # evidence without admitting broad bright pavement/vehicle surfaces.
        local_white=cv2.inRange(hsv,(0,0,70),(179,95,255))
        background=cv2.subtract(value,contrast)
        local_white[contrast<8]=0
        road_background=background[(valid>0)&(hsv[:,:,1]<=95)]
        # Gate the fallback by the visible road's lighting as a whole. A
        # per-pixel brightness cutoff would split a continuous line at shadows.
        if road_background.size and np.percentile(road_background,40)>=100:
            white=cv2.bitwise_or(white,local_white)
        white[contrast<8]=0
        return tuple(cv2.bitwise_and(mask,valid)for mask in (white,yellow))
