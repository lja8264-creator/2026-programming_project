"""Training-only cost for repeated ready-to-drive stops without pose progress."""
import math
import numpy as np
from .geometry import wrap


class StopBehavior:
    def __init__(self,rule,pose):
        self.rule=dict(rule)
        for key in ('grace_s','progress_m','progress_yaw_rad','max_cost'):
            value=rule[key]
            if not math.isfinite(value) or value<=0:raise ValueError('Invalid stop behavior '+key)
        if not math.isfinite(rule['rate']) or rule['rate']>=0:raise ValueError('Invalid stop behavior rate')
        if rule.get('stall_timeout_s') is not None:
            timeout=rule['stall_timeout_s'];penalty=rule.get('stall_failure_penalty',0.)
            if not math.isfinite(timeout) or timeout<=rule['grace_s'] or not math.isfinite(penalty) or penalty>=0:
                raise ValueError('Invalid training stall termination')
        self.anchor=np.asarray(pose,float).copy();self.wait=0.;self.cost=0.;self.total_seconds=0.;self.longest=0.

    def update(self,pose,elapsed,*,stationary,stop_requested,eligible=True,protected_seconds=0.,success=False):
        pose=np.asarray(pose,float)
        if not np.isfinite([*pose,elapsed,protected_seconds]).all() or elapsed<0 or not 0<=protected_seconds<=elapsed+1e-8:
            raise ValueError('Invalid stop behavior sample')
        progress=(np.linalg.norm(pose[:2]-self.anchor[:2])>=self.rule['progress_m'] or
                  abs(wrap(pose[2]-self.anchor[2]))>=self.rule['progress_yaw_rad'])
        if success or progress:
            self.anchor=pose.copy();self.wait=0.;return 0.
        if not eligible or not stationary or not stop_requested:return 0.
        duration=max(0.,elapsed-protected_seconds);previous=self.wait
        self.wait+=duration;self.total_seconds+=duration;self.longest=max(self.longest,self.wait)
        charged=max(0.,self.wait-self.rule['grace_s'])-max(0.,previous-self.rule['grace_s'])
        cost=-min(max(0.,self.rule['max_cost']+self.cost),-self.rule['rate']*charged)
        self.cost+=cost
        return cost
