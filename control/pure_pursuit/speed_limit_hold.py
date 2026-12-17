"""Hold increases of an already validated speed ceiling across fresh scans.

This ROS-free helper never authorizes a path or overrides a stop. Its caller
must supply only the active tracking speed ceiling after normal input checks.
"""
import math
from numbers import Real


class SpeedLimitHold:
    def __init__(self,clear_s=.3,minimum_scans=3):
        if (not self._finite(clear_s) or clear_s<0 or type(minimum_scans) is not int
                or minimum_scans<1):
            raise ValueError('Invalid speed-limit increase confirmation settings')
        self.clear_s=float(clear_s);self.minimum_scans=minimum_scans
        self.reset()

    @staticmethod
    def _finite(value):
        return isinstance(value,Real) and not isinstance(value,bool) and math.isfinite(value)

    @classmethod
    def _scan(cls,key):
        if isinstance(key,tuple) and len(key)==2:
            sec,nsec=key
            if type(sec) is int and type(nsec) is int and sec>=0 and 0<=nsec<10**9:
                return ('stamp',sec*10**9+nsec)
        elif cls._finite(key) and key>=0:
            return ('scalar',key)
        return None

    def reset(self):
        self.held_mps=None;self._last_now=None;self._last_scan=None
        self._clear_pending()

    def _clear_pending(self):
        self._since=None;self._pending_mps=None;self._scans=0

    def interrupted(self):
        """Abandon a pending increase; retain the ceiling and source history."""
        self._clear_pending()

    def update(self,desired_mps,now,scan_key):
        if not self._finite(desired_mps) or desired_mps<0:
            self.interrupted()
            raise ValueError('Expected a finite nonnegative speed ceiling')
        desired=float(desired_mps)
        # Initialization is only a ceiling, not an acceleration/drive grant.
        if self.held_mps is None:self.held_mps=desired
        valid_now=self._finite(now) and (self._last_now is None or now>=self._last_now)
        scan=self._scan(scan_key)
        increasing=(scan is not None and (self._last_scan is None
            or scan[0]==self._last_scan[0] and scan[1]>self._last_scan[1]))
        duplicate=scan is not None and scan==self._last_scan
        if not valid_now or scan is None or not increasing and not duplicate:
            self.interrupted()
            # Hazards still tighten the ceiling immediately despite a broken
            # confirmation clock. Never manufacture zero for a positive input.
            self.held_mps=min(self.held_mps,desired)
            return self.held_mps
        if self._last_now is not None and now-self._last_now>.3:self.interrupted()
        self._last_now=float(now)
        if increasing:self._last_scan=scan
        if desired<=self.held_mps:
            self.held_mps=desired;self.interrupted();return desired
        if self._since is None:self._since=float(now)
        self._pending_mps=desired if self._pending_mps is None else min(self._pending_mps,desired)
        if increasing:self._scans+=1
        # A duplicate callback cannot itself release a ceiling. The release
        # must coincide with another genuinely advancing observation.
        if increasing and now-self._since>=self.clear_s and self._scans>=self.minimum_scans:
            self.held_mps=min(desired,self._pending_mps)
            self.interrupted()
        return min(self.held_mps,desired)
