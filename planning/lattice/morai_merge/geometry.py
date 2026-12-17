"""Map-frame metres and radians; no ROS or control output."""
from dataclasses import dataclass
import math
import numpy as np


def angle_delta(a,b):return (a-b+math.pi)%(2*math.pi)-math.pi


@dataclass(frozen=True)
class Projection:
    station: float
    lateral: float
    distance: float
    heading: float
    height: float


class Line:
    def __init__(self, points):
        p=np.asarray(points,float)
        if p.ndim!=2 or p.shape[1]not in (2,3) or len(p)<2 or not np.isfinite(p).all():
            raise ValueError('Invalid centreline')
        if p.shape[1]==2:p=np.c_[p,np.zeros(len(p))]
        keep=np.r_[True,np.linalg.norm(np.diff(p[:,:2],axis=0),axis=1)>1e-5];p=p[keep]
        if len(p)<2:raise ValueError('Zero-length centreline')
        self.points=p;self.delta=np.diff(p[:,:2],axis=0)
        self.ds=np.linalg.norm(self.delta,axis=1);self.arc=np.r_[0.,self.ds.cumsum()]
        self.length=float(self.arc[-1]);self.unit=self.delta/self.ds[:,None]

    def at(self,s):
        return np.array([np.interp(s,self.arc,self.points[:,j])for j in range(3)])

    def heading(self,s):
        i=min(len(self.ds)-1,max(0,int(np.searchsorted(self.arc,s,side='right')-1)))
        return math.atan2(self.unit[i,1],self.unit[i,0])

    def project(self,point,*,previous=None,forward=25.,heading=None,unique=False):
        p=np.asarray(point,float)
        if p.size<2 or not np.isfinite(p).all():raise ValueError('Invalid point')
        raw=np.sum((p[:2]-self.points[:-1,:2])*self.delta,axis=1)/self.ds**2
        t=np.clip(raw,0.,1.);res=p[:2]-self.points[:-1,:2]-t[:,None]*self.delta
        dist=np.linalg.norm(res,axis=1);stations=self.arc[:-1]+t*self.ds
        if heading is not None:
            direction=np.array([math.cos(heading),math.sin(heading)])
            dist=np.where(self.unit@direction>math.cos(math.radians(35.)),dist,np.inf)
        if previous is not None:
            dist=np.where((stations>=previous-2.)&(stations<=previous+forward),dist,np.inf)
        i=int(np.argmin(dist))
        if not np.isfinite(dist[i]):raise ValueError('Route progress unavailable')
        alternatives=np.flatnonzero(dist<=dist[i]+.2)
        if unique and len(alternatives)>1 and np.any(np.diff(alternatives)>1):
            raise ValueError('Ambiguous centreline projection')
        lateral=float(self.unit[i,0]*res[i,1]-self.unit[i,1]*res[i,0])
        return Projection(float(stations[i]),lateral,float(dist[i]),self.heading(stations[i]),
                          float(np.interp(stations[i],self.arc,self.points[:,2])))

    def slice(self,start,end,step=1.):
        if end<=start:raise ValueError('Empty centreline slice')
        s=np.linspace(max(0.,start),min(self.length,end),max(2,int(math.ceil((end-start)/step))+1))
        return np.array([self.at(x)for x in s])


def joined(rows):
    points=[]
    for row in rows:
        p=Line(row['points']).points
        if points:
            if np.linalg.norm(points[-1][:2]-p[0,:2])>.75:raise ValueError('Disconnected map links')
            p=p[1:]
        points.extend(p)
    return Line(points)
