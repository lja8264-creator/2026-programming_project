"""Bounded asynchronous geometry fitting; the caller still validates sensors.

No ROS, vehicle commands or mutable planner state is used by the worker.
Completed geometry is only a proposal, never an executable safety decision.
"""
from dataclasses import replace
import time
import numpy as np
from .turn_connector import fit_turn,bounded_curvature
from .lattice_core import vehicle_samples


def _fit_window(reference,pose,road,cfg,station,horizon,settings):
    remaining=float(np.linalg.norm(np.diff(reference,axis=0),axis=1).sum())-station
    terminal=remaining<=40. and horizon+settings.preview_extension_m>=remaining-.01
    preferred=settings;alternate=None;began=None
    if terminal:
        began=time.monotonic()
        fine=replace(settings,knot_spacing_m=min(settings.knot_spacing_m,1.5),
            max_iterations=max(settings.max_iterations,80))
        needs_endpoint_surface=False
        if hasattr(road,'endcaps'):
            direction=reference[-1]-reference[-2];yaw=np.array([np.arctan2(direction[1],direction[0])])
            body=vehicle_samples(np.asarray(reference[-1:]),yaw,cfg,0.)
            needs_endpoint_surface=bool(np.min(road.clearance(body,yaw,include_endcaps=False))<0.)
        # A terminal pose straddling a link seam needs local spline freedom.
        # Keep the successful coarse-first policy for other short curves.
        preferred,alternate=(fine,settings) if needs_endpoint_surface else (settings,fine)
    result=fit_turn(reference,pose,road,cfg,station,horizon,preferred)
    if result is not None or not terminal:return result
    # Clearance to the union of mapped lane surfaces is non-convex. A zero
    # offset can converge to an infeasible seam even when a small displaced
    # initialization finds a fully valid curve. These are search seeds only;
    # all original road/curvature constraints and the single budget remain.
    for offset in (-.25,.25):
        budget=settings.max_solve_s-(time.monotonic()-began)
        if budget<=.05:return None
        result=fit_turn(reference,pose,road,cfg,station,horizon,
            replace(preferred,max_solve_s=budget),initial_offset_m=offset)
        if result is not None:return result
    budget=settings.max_solve_s-(time.monotonic()-began)
    if budget<=.05:return None
    return fit_turn(reference,pose,road,cfg,station,horizon,replace(alternate,max_solve_s=budget))


def fit_preview_turn(reference,pose,road,cfg,station,horizon,settings,commitment=None):
    """Solve the nearby bend before optimizing a long cruising window.

    A 100m horizon can include several junctions and exhaust the solver budget
    on every retry. The checked connector can later append the raw reference;
    its initial optimization need only cover the next bend. Preserve the one
    worker budget and try the full window if the nearby fit is infeasible.
    """
    started=time.monotonic()
    if commitment is not None:
        xy=commitment['xy'];yaw=commitment['yaw'];stations=commitment['stations']
        arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        current=int(np.argmin(np.linalg.norm(xy-pose[:2],axis=1)))
        # Leave a checked lead-in while the worker runs; do not refit the
        # geometry underneath a moving car on each completed proposal.
        target=arc[-1]-20.
        nominal=int(np.searchsorted(arc,target))
        # Adjacent samples produce different spline knot phases. Try both
        # sides of the overlap boundary within the same total time budget.
        for anchor in (nominal,nominal-1,nominal+1):
            if not current<anchor<len(xy) or arc[anchor]-arc[current]<5.:continue
            remaining=settings.max_solve_s-(time.monotonic()-started)
            if remaining<=.05:return None
            entry=np.r_[xy[anchor],yaw[anchor],pose[3]]
            tail=_fit_window(reference,entry,road,cfg,float(stations[anchor]),min(horizon,20.),
                replace(settings,max_solve_s=remaining))
            if tail is not None:
                joined=dict(tail,xy=np.vstack([xy[:anchor],tail['xy']]),
                    yaw=np.r_[yaw[:anchor],tail['yaw']],stations=np.r_[stations[:anchor],tail['stations']],
                    max_deviation_m=max(commitment['max_deviation_m'],tail['max_deviation_m']))
                if bounded_curvature(joined['xy'],joined['yaw'],cfg.route_curvature_limit):return joined
        remaining=settings.max_solve_s-(time.monotonic()-started)
        if remaining<=.05:return None
        settings=replace(settings,max_solve_s=remaining)
        started=time.monotonic()
    # A stopped entry has no committed curve yet. Solve a shorter local
    # window first so a distant exit cannot prevent a feasible initial curve;
    # the normal prefetch worker extends its immutable geometry immediately.
    nearby=min(horizon,15. if pose is not None and abs(pose[3])<.5 else 35.)
    result=_fit_window(reference,pose,road,cfg,station,nearby,settings)
    if result is not None or nearby>=horizon:return result
    remaining=settings.max_solve_s-(time.monotonic()-started)
    if remaining<=.05:return None
    return _fit_window(reference,pose,road,cfg,station,horizon,
        replace(settings,max_solve_s=remaining))


class TurnFitJob:
    def __init__(self,executor):
        self.executor=executor;self.future=None;self.retry_at=-float('inf');self.error=None
        self.audit={}

    def poll(self,reference,pose,road,cfg,station,horizon,settings,now,commitment=None):
        result=None
        if self.future is not None and self.future.done():
            try:result=self.future.result();self.error=None
            except Exception as error:self.error=str(error)
            self.audit.update(completed_at=now,result_points=0 if result is None else len(result['xy']),
                result_end_station=None if result is None else float(result['stations'][-1]))
            # Retry backoff belongs to a failed solve. A successful finite
            # connector may already need its next extension while driving.
            self.future=None;self.retry_at=now if result is not None else now+settings.retry_s
        if result is None and self.future is None and now>=self.retry_at:
            self.error=None
            # Snapshot the entry and settings; a new mission gets a different
            # job object, so an old result cannot enter the new selector.
            args=(np.array(reference,copy=True),np.array(pose,copy=True),road,replace(cfg),station,horizon,settings)
            if commitment is not None:
                snapshot={k:v.copy() if isinstance(v,np.ndarray)else v for k,v in commitment.items()}
                args=(*args,snapshot)
            self.future=self.executor.submit(fit_preview_turn,*args)
            self.audit.update(submitted_at=now,station=float(station),horizon=float(horizon),
                commitment_points=0 if commitment is None else len(commitment['xy']))
        return result

    def close(self):
        if self.future is not None:self.future.cancel()
