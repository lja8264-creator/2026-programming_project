"""Bounded stop-and-revalidate window for an already active auto mission."""
import math


class DataHold:
    def __init__(self,clear_s=.3,minimum_scans=2):
        if not math.isfinite(clear_s) or clear_s<.3:
            raise ValueError('Clear window must be at least 0.3 seconds')
        if not isinstance(minimum_scans,int) or isinstance(minimum_scans,bool) or minimum_scans<2:
            raise ValueError('Clear window needs at least two distinct scans')
        self.clear_s=clear_s;self.minimum_scans=minimum_scans
        self.cancel()

    def cancel(self):
        self.deadline=0.;self.since=None;self.scan=None;self.scans=0

    def waiting(self,now):
        if self.deadline and now>self.deadline:self.cancel()
        return bool(self.deadline)

    def interrupted(self,now,was_active):
        if was_active and not self.deadline:self.deadline=now+1.5
        self.since=None;self.scan=None;self.scans=0
        return self.waiting(now)

    def ready(self,now,scan):
        if not self.waiting(now):return False
        if self.since is None:self.since=now
        if self.scan is None or scan>self.scan:self.scan=scan;self.scans+=1
        if now-self.since>=self.clear_s and self.scans>=self.minimum_scans:
            self.cancel();return True
        return False
