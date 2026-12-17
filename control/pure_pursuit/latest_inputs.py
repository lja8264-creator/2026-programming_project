"""Bounded latest-input mailbox; a planner consumes one immutable input batch.

Callbacks only store messages. Only the planning thread mutates planner state.
Odometry retains interpolation history; sensor/state/route samples coalesce.
"""
from collections import deque
from threading import Lock
import time


class LatestInputs:
    def __init__(self,pose_history=256,history_keys=('pose',)):
        self.lock=Lock();self.sequence=0;self.latest={};self.poses=deque(maxlen=pose_history)
        self.history_keys=frozenset(history_keys)

    def put(self,key,message,received=None):
        received=time.monotonic() if received is None else received
        with self.lock:
            self.sequence+=1;entry=(self.sequence,key,message,received)
            if key in self.history_keys:self.poses.append(entry)
            else:self.latest[key]=entry

    def take(self):
        with self.lock:
            entries=list(self.latest.values())+list(self.poses)
            self.latest.clear();self.poses.clear()
        return sorted(entries,key=lambda e:e[0])
