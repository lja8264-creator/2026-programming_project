"""Opt-in long-range Camera-1 preprocessing; production filters stay intact."""
import numpy as np
import cv2

from morai_camera.lane_core import LaneDetector


class FarLaneDetector(LaneDetector):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.projection is not None:
            # Increasing the field of search must not increase the minimum
            # physical lane width. Preserve the original 5.6m profile's limit.
            self.min_lane_width_ratio=(.22*5.6)/self.projection.width

    def trim_observed_pair(self,fits,h,w):
        # Perspective/ground-plane error grows toward the horizon. Keep only
        # a continuous, geometrically valid observed pair from near to far;
        # never bridge an invalid near section or extrapolate a missing side.
        if all(f is not None for f in fits):
            lo=max(f[1]for f in fits);hi=min(f[2]for f in fits)
            rows=np.arange(hi,lo-1,-1)
            if len(rows):
                left,right=[np.polyval(f[0],rows/(h-1))for f in fits]
                width=right-left
                low=np.minimum.accumulate(width);high=np.maximum.accumulate(width)
                span=self.projection.width if self.projection is not None else 5.6
                variation_pixels=(.159*5.6)/span*w
                valid=(np.isfinite(left)&np.isfinite(right)&(left>=0)&(right<w)
                    &(width>=w*self.min_lane_width_ratio)&(width<=w*.85)
                    &(high-low<=variation_pixels))
                bad=np.flatnonzero(~valid)
                count=int(bad[0])if len(bad)else len(rows)
                if count and rows[0]-rows[count-1]>=h*.25:
                    fits=[(f[0],int(rows[count-1]),int(rows[0]))for f in fits]
        return fits

    def validate_fits(self,fits,h,w):
        current=self.trim_observed_pair(fits,h,w)
        accepted=super().validate_fits(current,h,w)
        # Keep acquisition confirmations and jump rejection, but publish the
        # CURRENT frame's coefficients. Pixel-space EMA represents an older
        # ego pose while carrying the current timestamp. The trial controller
        # already filters after aligning both curves to the measured ego pose.
        for side,fit in enumerate(accepted):
            if fit is not None:
                accepted[side]=current[side]
                self.previous[side]=current[side][0].copy()
        return accepted

    def update_center(self,fits,h,w,now=None):
        if all(f is not None for f in fits):
            # The two current boundaries already passed per-side jump tests.
            # Avoid a second EMA of a midpoint in mismatched ego coordinates.
            self.center=None
        return super().update_center(fits,h,w,now)

    @staticmethod
    def fit_curve(xs,ys,height):
        # Group/sort once. The production implementation scans all pixels
        # again for every row, which is expensive on native 1920x1080 images.
        xs=np.asarray(xs);ys=np.asarray(ys)
        if len(xs)!=len(ys)or not len(xs):return None
        order=np.lexsort((xs,ys));sorted_y=ys[order];sorted_x=xs[order]
        rows,starts,counts=np.unique(sorted_y,return_index=True,return_counts=True)
        if len(rows)<30 or np.ptp(rows)<height*.25:return None
        centers=(sorted_x[starts+(counts-1)//2].astype(float)+sorted_x[starts+counts//2])/2
        t=rows/(height-1);good=np.ones(len(rows),dtype=bool)
        for _ in range(4):
            if good.sum()<25 or np.ptp(rows[good])<height*.25:return None
            coef=np.polyfit(t[good],centers[good],2)
            residual=np.abs(centers-np.polyval(coef,t))
            good=residual<=max(5.,2.5*np.median(residual[good]))
        if good.sum()<25 or np.ptp(rows[good])<height*.25:return None
        return np.polyfit(t[good],centers[good],2),int(rows[good].min()),int(rows[good].max())

    def process(self,frame,*,detect=True):
        overlay,debug=super().process(frame,detect=detect)
        if getattr(self.projection,'camera_id',1)==5:
            y=self.projection.crop_top+20
            label=f'Camera 5 BEV: {self.projection.near:g}-{self.projection.far:g}m'
            cv2.rectangle(overlay,(8,y-17),(320,y+5),(25,25,25),-1)
            cv2.putText(overlay,label,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1)
        self.last_source=frame.copy();self.last_overlay=overlay;self.last_debug=debug
        return overlay,debug

    @staticmethod
    def color_masks(frame,roi=None):
        # Near tunnel pavement and distant sunlit pavement need different
        # brightness estimates. Overlap each source-image band so filtering
        # never treats its artificial boundary as an image edge.
        height,width=frame.shape[:2]
        output=[np.zeros((height,width),np.uint8),np.zeros((height,width),np.uint8)]
        step=max(4,round(width/80))
        for top in range(0,height,step):
            low=max(0,top-step//2);high=min(height,top+step+step//2)
            masks=LaneDetector.color_masks(frame[low:high],None if roi is None else roi[low:high])
            stop=min(height,top+step)
            for target,mask in zip(output,masks):target[top:stop]=mask[top-low:stop-low]
        return tuple(output)
