"""Independent fresh-scan proof for one fixed map-frame return curve.

No ROS or control output. A proof is advisory until the selector rechecks it.
"""
from copy import deepcopy
import threading
from .local_route_core import LocalRouteSelector
from .lattice_core import projection


class ReturnConfirmation:
    def __init__(self,clock=None):
        self.clock=clock
        self.lock=threading.RLock();self.owner=None;self.path=None;self.validator=None
        self.generation=0;self.offer_at=0.;self.checked_at=None;self.approved=False
        self.audit={'confirmed_scans':0,'confirmation_reason':'NO_PROPOSAL'}

    def clear(self,owner=None):
        with self.lock:
            if owner is not None and self.owner is not owner:return
            self.generation+=1;self.owner=None;self.path=None;self.approved=False
            self.checked_at=None;self.audit={'confirmed_scans':0,'confirmation_reason':'NO_PROPOSAL'}

    def offer(self,owner,path,now):
        with self.lock:
            if self.owner is not owner or self.path is None:
                self.generation+=1;self.owner=owner;self.path=deepcopy(path)
                self.validator=LocalRouteSelector(owner.reference,owner.road,owner.cfg,
                    prefix_braking=(owner.prefix_reaction,owner.prefix_deceleration))
                self.approved=False;self.checked_at=None
                self.audit={'confirmed_scans':0,'confirmation_reason':'WAIT_INDEPENDENT_SCAN'}
            self.remembered=deepcopy(list(owner.avoidance_blockers.values()))
            self.offer_at=now

    def observe(self,pose,objects,now,scan_key):
        with self.lock:
            if self.path is None:return
            generation=self.generation;path=self.path;validator=self.validator
            remembered=self.remembered;offered=self.offer_at
        valid=False;kept=None
        if 0<=now-offered<=.8:
            station,*_=projection(validator.reference,pose)
            horizon=max(35.,min(100.,abs(pose[3])*8.))
            kept=validator.committed(pose,list(objects)+remembered,station,horizon,path=path)
            valid=kept is not None
        with self.lock:
            if generation!=self.generation:return
            duplicate=scan_key==validator.return_scan
            previously_approved=self.approved
            confirmed=validator.confirm_return(valid,now,scan_key)
            self.approved=confirmed or (previously_approved and valid and duplicate
                and validator.return_scans>=3 and validator.return_callback_gap_s is not None
                and 0<=validator.return_callback_gap_s<=.3)
            self.checked_at=now
            self.audit=dict(confirmed_scans=validator.return_scans,
                confirmation_reason=validator.return_confirmation_reason,
                callback_gap_s=validator.return_callback_gap_s,
                clear_duration_s=None if validator.return_clear_since is None else now-validator.return_clear_since,
                independent_scan_confirmation=True)
            if valid:self.path=kept
            else:
                self.path=None;self.approved=False

    def ready(self,owner,now):
        if self.clock is not None:now=self.clock()
        with self.lock:
            fresh=self.checked_at is not None and 0<=now-self.checked_at<=.15
            return (deepcopy(self.path) if self.owner is owner and self.approved and fresh else None,
                    dict(self.audit))

    def invalidate(self,now):
        with self.lock:
            if self.validator is not None:self.validator.confirm_return(False,now,None)
            self.approved=False;self.checked_at=None
            self.audit={'confirmed_scans':0,'confirmation_reason':'INVALID_FRESH_INPUT'}
