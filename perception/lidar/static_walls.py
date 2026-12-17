"""Short-lived map-frame wall geometry; no velocity extrapolation or box completion."""
from collections import deque
import math
import numpy as np


def angle_delta(a,b):return (a-b+math.pi/2)%math.pi-math.pi/2


class StaticWalls:
    def __init__(self,max_age=.8):
        self.max_age=max_age;self.walls={};self.next_id=1;self.clock=None

    def reset(self):
        self.walls.clear();self.clock=None

    def matches(self,segments,now):
        for a,b,z0,z1 in segments or []:
            a=np.asarray(a);b=np.asarray(b);delta=b-a
            angle=math.atan2(delta[1],delta[0]);center=(a+b)/2
            for wall in self.walls.values():
                if now-wall['seen']>self.max_age or abs(angle_delta(angle,wall['angle']))>math.radians(7):continue
                tangent=np.array([math.cos(wall['angle']),math.sin(wall['angle'])]);normal=np.array([-tangent[1],tangent[0]])
                lo,hi=sorted((a@tangent,b@tangent))
                if (abs(center@normal-wall['offset'])<=.22
                        and max(wall['lo']-hi,lo-wall['hi'],0.)<=.6
                        and min(z1,wall['z1'])-max(z0,wall['z0'])>=.25):return True
        return False

    def update(self,observations,now):
        if self.clock is not None and now<self.clock:self.reset()
        self.clock=now
        self.walls={k:w for k,w in self.walls.items() if now-w['seen']<=self.max_age}
        for stamp,(a,b,z0,z1) in observations:
            if now-stamp>self.max_age or stamp>now+.001:continue
            a=np.asarray(a,float);b=np.asarray(b,float);delta=b-a
            if np.linalg.norm(delta)<1. or z1-z0<.35:continue
            angle=math.atan2(delta[1],delta[0]);center=(a+b)/2
            chosen=None;score=float('inf')
            for wall in self.walls.values():
                if abs(angle_delta(angle,wall['angle']))>math.radians(7):continue
                tangent=np.array([math.cos(wall['angle']),math.sin(wall['angle'])]);normal=np.array([-tangent[1],tangent[0]])
                offset=abs(center@normal-wall['offset'])
                if offset>.22:continue
                lo,hi=sorted((a@tangent,b@tangent))
                gap=max(wall['lo']-hi,lo-wall['hi'],0.)
                if gap>.6 or min(z1,wall['z1'])-max(z0,wall['z0'])<.25:continue
                cost=offset+gap
                if cost<score:score=cost;chosen=wall
            if chosen is None:
                tangent=delta/np.linalg.norm(delta);normal=np.array([-tangent[1],tangent[0]])
                chosen={'id':self.next_id,'angle':angle,'offset':float(center@normal),
                        'seen':stamp,'samples':deque(maxlen=40),'last_geometry_stamp':None}
                self.walls[self.next_id]=chosen;self.next_id+=1
            wall=chosen
            # At most one orientation/offset correction per real scan. Repeated
            # previews and old object IDs cannot move or refresh a static wall.
            if wall['last_geometry_stamp'] is None or stamp>wall['last_geometry_stamp']:
                correction=np.clip(.15*angle_delta(angle,wall['angle']),-math.radians(.5),math.radians(.5))
                old_t=np.array([math.cos(wall['angle']),math.sin(wall['angle'])]);old_n=np.array([-old_t[1],old_t[0]])
                anchor=old_t*((wall.get('lo',center@old_t)+wall.get('hi',center@old_t))/2)+old_n*wall['offset']
                wall['angle']+=float(correction)
                tangent=np.array([math.cos(wall['angle']),math.sin(wall['angle'])]);normal=np.array([-tangent[1],tangent[0]])
                wall['offset']=float(anchor@normal)
                wall['offset']+=float(np.clip(.2*(center@normal-wall['offset']),-.035,.035))
                wall['last_geometry_stamp']=stamp
            signature=(stamp,tuple(a),tuple(b))
            if not any(x[0]==signature for x in wall['samples']):
                wall['samples'].append((signature,a.copy(),b.copy(),z0,z1))
            wall['seen']=max(wall['seen'],stamp)
            while wall['samples'] and now-wall['samples'][0][0][0]>self.max_age:wall['samples'].popleft()
            tangent=np.array([math.cos(wall['angle']),math.sin(wall['angle'])]);normal=np.array([-tangent[1],tangent[0]])
            ends=np.vstack([p for _,a0,b0,_,_ in wall['samples'] for p in (a0,b0)])@tangent
            wall['lo'],wall['hi']=float(ends.min()),float(ends.max())
            wall['z0']=min(x[3] for x in wall['samples']);wall['z1']=max(x[4] for x in wall['samples'])
        output=[]
        for wall in self.walls.values():
            tangent=np.array([math.cos(wall['angle']),math.sin(wall['angle'])]);normal=np.array([-tangent[1],tangent[0]])
            a=tangent*wall['lo']+normal*wall['offset'];b=tangent*wall['hi']+normal*wall['offset']
            output.append((wall['id'],a,b,wall['z0'],wall['z1']))
        return output
