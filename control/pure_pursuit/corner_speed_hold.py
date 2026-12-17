"""Retain a nominal speed ceiling until a corner is actually complete.

The optional bounded increase requires independent fresh evidence supplied by
the caller. Path/obstacle validation and emergency authority remain outside.
"""
import math
from numbers import Integral,Real


class CornerSpeedHold:
    def __init__(self,clear_s=.3,minimum_scans=3,increase_rate_mps2=1.):
        if (not self._finite(clear_s) or clear_s<0 or type(minimum_scans) is not int
                or minimum_scans<1 or not self._finite(increase_rate_mps2) or increase_rate_mps2<=0):
            raise ValueError('Invalid corner speed confirmation settings')
        self.clear_s=float(clear_s);self.minimum_scans=minimum_scans
        self.increase_rate_mps2=float(increase_rate_mps2)
        self.reset()

    @staticmethod
    def _finite(value):
        return isinstance(value,Real) and not isinstance(value,bool) and math.isfinite(value)

    @classmethod
    def _scan(cls,key):
        if isinstance(key,tuple) and len(key)==2:
            sec,nsec=key
            if (isinstance(sec,Integral) and isinstance(nsec,Integral)
                    and not isinstance(sec,bool) and not isinstance(nsec,bool)
                    and sec>=0 and 0<=nsec<10**9):
                return ('stamp',int(sec)*10**9+int(nsec))
        elif cls._finite(key) and key>=0:return ('scalar',key)
        return None

    def _clear_confirmation(self):
        self._since=None;self._scans=0;self._confirmation_mode=None

    def reset(self):
        self._active=False;self._ceiling=None;self._last_now=None;self._last_scan=None;self._last_fresh_now=None
        self._clear_confirmation()
        self._status=dict(state='IDLE',cap_mps=None,reason='RESET',confirmed_scans=0)

    @property
    def status(self):return dict(self._status)

    def update(self,requested_mps,now,scan_key,turning:bool,release_ready:bool,*,ramp_ready=False):
        scan=self._scan(scan_key)
        if (not self._finite(requested_mps) or requested_mps<0 or not self._finite(now)
                or scan is None or type(turning) is not bool or type(release_ready) is not bool
                or type(ramp_ready) is not bool):
            self._clear_confirmation()
            self._status=dict(state='TURN_HOLD' if self._active else 'IDLE',cap_mps=self._ceiling,
                reason='INVALID_INPUT',confirmed_scans=0)
            raise ValueError('Expected finite nonnegative speed, finite time, source scan and boolean evidence')
        requested=float(requested_mps)
        backward=self._last_now is not None and now<self._last_now
        gap=self._last_now is not None and now-self._last_now>.3
        new_scan=(self._last_scan is None or scan[0]==self._last_scan[0] and scan[1]>self._last_scan[1])
        stale_scan=not new_scan and scan!=self._last_scan
        previous_fresh=self._last_fresh_now
        if backward or gap or stale_scan:self._clear_confirmation()
        if not backward:self._last_now=float(now)
        if new_scan and not backward:self._last_scan=scan;self._last_fresh_now=float(now)
        if not self._active and turning:
            self._active=True;self._ceiling=requested;self._clear_confirmation()
        if not self._active:
            self._status=dict(state='IDLE',cap_mps=requested,reason='NO_CORNER_EPISODE',confirmed_scans=0)
            return requested
        decreased=requested<self._ceiling
        self._ceiling=min(self._ceiling,requested)
        reason='TURNING' if turning else 'WAIT_RELEASE_EVIDENCE'
        mode='release' if not turning and release_ready else 'ramp' if ramp_ready else None
        if mode is None:
            self._clear_confirmation()
        elif backward or stale_scan:
            reason='CLOCK_BACKWARDS' if backward else 'SOURCE_SCAN_BACKWARDS'
        else:
            if mode!=self._confirmation_mode or mode=='ramp' and decreased:
                self._clear_confirmation();self._confirmation_mode=mode
            if self._since is None:self._since=float(now)
            if new_scan:self._scans+=1
            reason=('WAIT_FRESH_RELEASE_SCAN' if not new_scan else 'CONFIRMING_STRAIGHT_RELEASE') if mode=='release' else (
                'WAIT_FRESH_RAMP_SCAN' if not new_scan else 'CONFIRMING_SAFE_RAMP')
            if new_scan and now-self._since>=self.clear_s and self._scans>=self.minimum_scans:
                if mode=='release':
                    self._active=False;self._ceiling=None;self._clear_confirmation()
                    self._status=dict(state='IDLE',cap_mps=requested,reason='RELEASE_CONFIRMED',confirmed_scans=0)
                    return requested
                # Only elapsed time between advancing source observations can
                # fund an increase. Confirmation time, duplicate callbacks and
                # clock/input gaps never accumulate into a later speed jump.
                dt=0. if previous_fresh is None else max(0.,min(.3,now-previous_fresh))
                self._ceiling=min(requested,self._ceiling+self.increase_rate_mps2*dt)
                reason='BOUNDED_SAFE_RAMP'
        self._status=dict(state='TURN_RAMP' if reason=='BOUNDED_SAFE_RAMP' else 'TURN_HOLD',cap_mps=self._ceiling,reason=reason,
            confirmed_scans=self._scans,release_elapsed_s=0. if self._since is None else max(0.,now-self._since),
            confirmation_restarted=bool(gap),increase_rate_mps2=self.increase_rate_mps2)
        return self._ceiling
