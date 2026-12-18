import math
import numpy as np
from morai_navigation.lattice_core import collides,LatticeConfig

def reference_collision(xy,yaw,obstacles,cfg):
    """Vector SAT at dense samples; margin includes a sample-step sweep buffer."""
    ego_axis=np.column_stack([np.cos(yaw),np.sin(yaw)])
    ego_left=np.column_stack([-np.sin(yaw),np.cos(yaw)])
    center=xy+ego_axis*((cfg.front-cfg.rear)/2)
    e0=(cfg.front+cfg.rear)/2+cfg.margin+cfg.step
    e1=cfg.half_width+cfg.margin+cfg.step
    for ob in obstacles:
        c=np.asarray(ob['center'])[:2];size=np.maximum(np.asarray(ob['size'])[:2]/2,.15)
        angle=ob['yaw'];u=np.array([math.cos(angle),math.sin(angle)]);v=np.array([-u[1],u[0]])
        delta=center-c
        overlap=np.ones(len(xy),bool)
        for axis in (ego_axis,ego_left,np.broadcast_to(u,ego_axis.shape),np.broadcast_to(v,ego_axis.shape)):
            separation=np.abs(np.sum(delta*axis,axis=1))
            extent=e0*np.abs(np.sum(ego_axis*axis,axis=1))+e1*np.abs(np.sum(ego_left*axis,axis=1))
            extent+=size[0]*np.abs(axis@u)+size[1]*np.abs(axis@v)
            overlap &= separation<=extent
        if overlap.any():return True
    return False


def test_batched_sat_matches_previous_four_axis_collision_test():
    rng=np.random.default_rng(161)
    for _ in range(120):
        n=int(rng.integers(1,45));count=int(rng.integers(1,35))
        xy=rng.uniform(-8,8,(n,2));yaw=rng.uniform(-np.pi,np.pi,n)
        obstacles=[{'center':rng.uniform(-15,15,2),'size':rng.uniform(0,6,2),'yaw':rng.uniform(-np.pi,np.pi)} for _ in range(count)]
        cfg=LatticeConfig()
        assert collides(xy,yaw,obstacles,cfg)==reference_collision(xy,yaw,obstacles,cfg)
