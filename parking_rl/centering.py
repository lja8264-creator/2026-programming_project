"""Equal side clearances from the whole body to the target bay's boundary paint."""
import math
import numpy as np
from .geometry import box,rotation


class Centering:
    def __init__(self,config,bay):
        rule=config.get('centering',{});self.enabled=bool(rule.get('enabled',False))
        self.scale=float(rule.get('lateral_scale_m',.15))
        if not math.isfinite(self.scale) or self.scale<=0:raise ValueError('Invalid centering scale')
        for name in ('center_progress','centered_success'):
            weight=float(config['reward'].get(name,0.))
            if not math.isfinite(weight) or weight<0:raise ValueError(f'{name} must be finite and nonnegative')
        if not self.enabled:return
        self.boundary=box(bay)
        if self.boundary.shape!=(4,2) or not np.isfinite(self.boundary).all():
            raise ValueError('Centering requires a finite quadrilateral target bay')
        edges=np.roll(self.boundary,-1,axis=0)-self.boundary
        area=np.sum(self.boundary[:,0]*np.roll(self.boundary[:,1],-1)-self.boundary[:,1]*np.roll(self.boundary[:,0],-1))
        lengths=np.linalg.norm(edges,axis=1)
        if abs(area)<1e-9 or np.any(lengths<1e-9):raise ValueError('Degenerate centering boundary')
        self.inward=np.column_stack((-edges[:,1],edges[:,0]))*np.sign(area)/lengths[:,None]
        opening=int(bay.get('entrance_edge',3))
        if opening not in range(4):raise ValueError('Invalid centering entrance edge')
        sides=bay.get('centering_edges',[(opening+1)%4,(opening-1)%4])
        if len(sides)!=2 or any(i not in range(4) for i in sides) or (sides[0]-sides[1])%4!=2:
            raise ValueError('Centering edges must identify opposite boundary edges')
        midpoints=(self.boundary+np.roll(self.boundary,-1,axis=0))/2
        lateral=(midpoints-np.array([bay['x'],bay['y']]))@rotation(bay['yaw'])[:,1]
        self.left,self.right=sorted(sides,key=lambda index:lateral[index],reverse=True)
        self.half_paint=float(bay.get('boundary_line_width',0.))/2
        self.margin=float(config['simulation']['containment_margin'])

    def measure(self,body):
        if not self.enabled:
            return dict(center_error_m=None,left_clearance_m=None,right_clearance_m=None,center_quality=0.)
        distances=np.sum((body[:,None,:]-self.boundary[None,:,:])*self.inward[None,:,:],axis=2)
        clearances=distances.min(0)-self.half_paint
        left=float(clearances[self.left]);right=float(clearances[self.right])
        error=abs(left-right)/2
        # No potential for being on the centerline while still outside the bay.
        inside=bool(np.all(clearances>=self.margin-1e-9))
        quality=math.exp(-.5*(error/self.scale)**2) if inside else 0.
        return dict(center_error_m=error,left_clearance_m=left,right_clearance_m=right,center_quality=quality)
