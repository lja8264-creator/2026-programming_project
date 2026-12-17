"""Pair measured ego state and steering from the same MORAI status packet.

Caller serializes push/read with its receive lock. No timestamps are rewritten,
no state is extrapolated, and each receipt age belongs to the selected packet.
"""
from collections import deque
import math


class MeasuredStatePairs:
    def __init__(self,capacity=64,tolerance_s=1e-6,max_age_s=.3):
        self.buffers={key:deque(maxlen=capacity) for key in ('state','telemetry')}
        self.tolerance=tolerance_s;self.max_age=max_age_s;self.last_stamp=float('-inf')
        self.paired_samples=0

    def push(self,key,payload,received):
        if key=='state':
            stamp=payload['header']['stamp'];stamp=stamp['sec']+stamp['nanosec']/1e9
        elif key=='telemetry':stamp=payload['stamp_sec']
        else:raise ValueError('Unknown measured-state stream')
        if not all(math.isfinite(x) for x in (stamp,received)):raise ValueError('NONFINITE_STATE_TIMESTAMP')
        self.buffers[key].append((stamp,received,payload))

    def read(self,now,monotonic_now):
        if not all(math.isfinite(x) for x in (now,monotonic_now)):raise ValueError('NONFINITE_STATE_TIMESTAMP')
        fresh={key:[x for x in values if 0<=now-x[0]<=self.max_age
                    and 0<=monotonic_now-x[1]<=self.max_age]
               for key,values in self.buffers.items()}
        matches=[(a,b) for a in fresh['state'] for b in fresh['telemetry']
                 if abs(a[0]-b[0])<=self.tolerance and min(a[0],b[0])>=self.last_stamp]
        if not matches:raise ValueError('WAIT_SYNCHRONIZED_STATE_AND_STEERING')
        a,b=max(matches,key=lambda pair:(min(pair[0][0],pair[1][0]),min(pair[0][1],pair[1][1])))
        self.last_stamp=min(a[0],b[0]);self.paired_samples+=1
        return a[2],b[2],[monotonic_now-a[1],monotonic_now-b[1]],dict(
            state_stamp_sec=a[0],steering_stamp_sec=b[0],difference_s=abs(a[0]-b[0]),
            state_age_s=now-a[0],steering_age_s=now-b[0])
