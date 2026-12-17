"""Conservative MGeo road-corridor test, used only to hide low terrain displays."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


class RoadMask:
    def __init__(self,folder,margin=.35):
        starts=[];ends=[];widths=[]
        for row in json.loads((Path(folder)/'link_set.json').read_text()):
            if row.get('lazy_init'):continue
            xy=np.asarray(row['points'],float)[:,:2]
            if len(xy)<2:continue
            width=float(row.get('width_start') or 3.5)
            if not np.isfinite(xy).all() or not 1<=width<=10:continue
            length=np.linalg.norm(np.diff(xy,axis=0),axis=1);good=length>.001
            starts.extend(xy[:-1][good]);ends.extend(xy[1:][good]);widths.extend([width/2+margin]*int(good.sum()))
        if not starts:raise ValueError('No valid road corridors')
        self.a=np.array(starts);self.v=np.array(ends)-self.a;self.length2=np.sum(self.v*self.v,axis=1)
        self.width=np.array(widths);self.tree=cKDTree(self.a+self.v/2)
        self.radius=float(self.width.max()+np.sqrt(self.length2).max()/2)

    def intersects(self,points):
        xy=np.asarray(points,float)[:,:2]
        for p,indices in zip(xy,self.tree.query_ball_point(xy,self.radius)):
            if not indices:continue
            i=np.array(indices);v=self.v[i];a=self.a[i]
            t=np.clip(np.sum((p-a)*v,axis=1)/self.length2[i],0,1)
            if np.any(np.linalg.norm(a+t[:,None]*v-p,axis=1)<=self.width[i]):return True
        return False
