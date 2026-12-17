"""Local, ordered rejoin of a cached rear-axle parking path (SI units)."""
import math
import numpy as np
from .parking_grid import rotation
from .parking_planner import integrate, wrap


class RecoveryActor:
    """Deterministic tanh MLP exported from the recovery PPO (no ROS torch dependency)."""
    def __init__(self, filename, vehicle):
        with np.load(filename, allow_pickle=False) as data:
            self.layers = [(data[f'w{i}'], data[f'b{i}']) for i in range(3)]
            if not np.allclose(data['vehicle'], [vehicle.wheelbase,vehicle.front,vehicle.rear,
                                                  vehicle.half_width,vehicle.max_steer]):
                raise ValueError('Recovery policy vehicle mismatch')
        self(np.zeros(28))

    def __call__(self, obs):
        for w,b in self.layers[:-1]:
            obs=np.tanh(w@obs+b)
        w,b=self.layers[-1]
        action=w@obs+b
        if action.shape!=(2,) or not np.isfinite(action).all():
            raise ValueError('Invalid recovery policy output')
        return np.clip(action,-1,1)


class Rejoin:
    def __init__(self, path, vehicle):
        self.path, self.vehicle = path, vehicle
        self.station = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path.poses[:, :2], axis=0), axis=1))]
        self.index = 0
        self.recovery = False
        self.bad = self.good = self.age = self.progress = 0.
        self.last_q = self.credited = 0.
        self.track_threat = False

    def window(self, distance):
        end = self.index
        while end+1 < len(self.station) and self.station[end+1]-self.station[self.index] <= distance:
            if self.path.directions[end+1] != self.path.directions[self.index]:
                break
            end += 1
        return end

    def observation(self, pose, speed, gear, grid):
        frame = rotation(pose[2])
        values = []
        for target in [self.path.poses[self.window(d)] for d in (0., .6, 1.5)] + [self.path.poses[-1]]:
            values.extend((target[:2]-pose[:2]) @ frame / 12.)
            yaw = target[2]-pose[2]
            values.extend((math.sin(yaw), math.cos(yaw)))
        values.extend((speed/2., {2:-1,4:1}.get(gear,0), float(self.recovery), self.path.directions[self.index]))
        # Eight bearing sectors retain small obstacles between individual rays.
        lo=np.maximum(grid.pixels([pose[:2]-8])[0]-1,0)
        hi=np.minimum(grid.pixels([pose[:2]+8])[0]+2,grid.data.shape[::-1])
        patch=grid.data[lo[1]:hi[1],lo[0]:hi[0]]
        occupied=np.pad(patch!=0,1,constant_values=True)
        yy,xx=np.nonzero(occupied)
        centers=grid.origin+(np.column_stack((xx,yy))+lo-.5)*grid.resolution
        delta=centers-pose[:2]
        sectors=np.floor((np.arctan2(delta[:,1],delta[:,0])-pose[2]+math.pi/8)/(math.pi/4)).astype(int)%8
        ranges=np.full(8,8.)
        np.minimum.at(ranges,sectors,np.maximum(0.,np.linalg.norm(delta,axis=1)-grid.resolution*.7072))
        values.extend(ranges/8.)
        return np.clip(values,-1,1).astype(np.float32)

    def probe(self, pose, grid):
        """Score only the ordered local window; certify endpoint and continuation."""
        target = self.path.poses[self.window(.9)]
        direction = self.path.directions[self.index]
        best, joined = 0., False
        for fraction in (0., -.5, .5, -1., 1.):
            arc = integrate(pose, fraction*self.vehicle.max_steer, direction*.9, self.vehicle.wheelbase)
            previous = pose
            for i, point in enumerate(arc):
                if not grid.sweep_clear([previous,point],self.vehicle):
                    break
                previous = point
                error = np.linalg.norm(point[:2]-target[:2])
                yaw = abs(wrap(point[2]-target[2]))
                best = max(best,(i+1)/len(arc)*math.exp(-2*error-3*yaw))
                if error<.12 and yaw<.07:
                    tail=self.path.poses[self.window(.9):self.window(1.5)+1]
                    joined |= grid.sweep_clear(np.vstack((point,tail)),self.vehicle)
        return best, joined

    def update(self, pose, nominal, grid, dt):
        old=self.progress
        if not self.recovery:
            # Adjacent waypoint only. Do not project to another branch at a crossing.
            i=self.index
            while i<self.window(.45) and np.linalg.norm(pose[:2]-self.path.poses[i+1,:2]) < np.linalg.norm(pose[:2]-self.path.poses[i,:2]):
                i+=1
            if nominal['reason']=='GEAR_CUSP_STOP' and i+1<len(self.station) and self.path.directions[i+1]!=self.path.directions[i] and nominal['gear']==(2 if self.path.directions[i+1]<0 else 4):
                i+=1
            self.index=i
            self.progress=max(old,self.station[i])
        ref=self.path.poses[self.index]
        lateral=abs(((pose[:2]-ref[:2])@rotation(ref[2]))[1])
        yaw=abs(wrap(pose[2]-ref[2]))
        horizon=self.path.poses[self.index:self.window(1.5)+1]
        blocked=not grid.sweep_clear(horizon,self.vehicle)
        sign=self.path.directions[self.index]
        arc=integrate(pose,nominal['steering_rad'],sign*.65,self.vehicle.wheelbase)
        threatened=not grid.sweep_clear(np.vstack((pose,arc)),self.vehicle)
        stalled=(lateral>.28 or yaw>.22) and self.progress-old<.01
        planned=nominal['reason'] in ('GEAR_CUSP_STOP','WAIT_GEAR_ACK','PARKED')
        self.track_threat=threatened and not planned
        self.bad=self.bad+dt if (threatened or stalled) and not planned else 0.
        gain=0.
        if self.recovery or self.bad>=.6:
            q,joined=self.probe(pose,grid)
            if not self.recovery:
                self.recovery=True
                self.last_q=q
                self.age=self.good=0.
            gain=min(1.-self.credited,max(0.,q-self.last_q))
            self.last_q=max(q,self.last_q)
            self.credited+=gain
            self.age+=dt
            self.good=self.good+dt if joined and lateral<.16 and yaw<.12 and not threatened and not blocked else 0.
            if self.good>=.5:
                self.recovery=False
                self.bad=0.
        return (self.progress-old)/max(.001,self.station[-1]),gain,lateral,yaw,blocked

    def command(self, action, pose, speed, gear, grid):
        steer,velocity=np.clip(action,-1,1)*[self.vehicle.max_steer,.5]
        wanted=4 if velocity>.025 else 2 if velocity<-.025 else gear
        clear=grid.sweep_clear(np.vstack((pose,integrate(pose,steer,np.sign(velocity)*(.15+abs(speed)*.5),self.vehicle.wheelbase))),self.vehicle)
        moving=clear and gear==wanted and abs(velocity)>.025
        return dict(steering_rad=float(steer),speed_mps=float(abs(velocity)) if moving else 0.,
                    gear=wanted if abs(speed)<.03 else gear,stop=not moving,done=False,reason='PPO_RECOVERY')
