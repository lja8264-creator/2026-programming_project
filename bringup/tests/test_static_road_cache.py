"""Reuse immutable map proofs only; body changes and new obstacles still check."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.lattice_core import vehicle_samples
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.local_route_core import LocalRouteSelector


def road(width=7.,capacity=16384):
    rows=[dict(idx='lane',points=[[0.,0.,0.],[220.,0.,0.]],width_start=width,width_end=width)]
    return LatticeRoad(rows,['lane'],cache_static_geometry=True,cache_capacity=capacity)


def body(x):
    xy=np.c_[np.asarray(x),np.zeros(len(x))];yaw=np.zeros(len(x))
    return vehicle_samples(xy,yaw,InspectionConfig()),yaw


def test_repeated_trimmed_world_geometry_reuses_exact_proofs_and_only_checks_new_tail(monkeypatch):
    r=road();calls=[];original=r._contains_uncached
    def checked(fp,yaw):calls.append(len(yaw));return original(fp,yaw)
    monkeypatch.setattr(r,'_contains_uncached',checked)
    fp,yaw=body(np.arange(5.,105.25,.25));assert r.contains(fp,yaw)
    assert r.contains(fp,yaw) and r.contains(fp[40:],yaw[40:])
    tail,angles=body([105.25,105.5]);assert r.contains(np.concatenate([fp[40:],tail]),np.r_[yaw[40:],angles])
    assert calls==[len(yaw),2]
    assert r.cache_statistics['hits']>len(yaw)


def test_different_body_heading_or_map_cannot_borrow_a_certificate():
    r=road();fp,yaw=body([10.,11.,12.]);assert r.contains(fp,yaw)
    shifted=fp.copy();shifted[:,:,1]+=10.;assert not r.contains(shifted,yaw)
    assert not r.contains(fp,np.full(len(yaw),np.pi))
    other=road(width=2.);assert not other.contains(fp,yaw)
    assert other.cache_statistics['entries']==0
    with pytest.raises(ValueError):r.width[:]=.1
    other_precision=road();assert other_precision.contains(fp.astype(np.float32),yaw.astype(np.float32))
    assert other_precision.cache_statistics['entries']==0


def test_new_obstacle_still_revokes_execution_after_map_cache_is_warm():
    r=road();xy=np.c_[np.arange(5.,105.25,.25),np.zeros(401)]
    core=LocalRouteSelector(xy,r,InspectionConfig());path=dict(xy=xy,yaw=np.zeros(len(xy)),global_follow=True)
    pose=np.array([5.,0.,0.,5.]);assert core.validate(path,pose,[])[0]
    assert core.validate(path,pose,[])[0] and r.cache_statistics['hits']>0
    car=dict(id=1,center=np.array([30.,0.,1.]),size=np.array([4.,1.8,2.]),yaw=0.)
    assert core.validate(path,pose,[car])==(False,'FULL_BODY_COLLISION')


def test_bounded_cache_is_safe_for_async_fit_and_execution_queries():
    r=road(capacity=8)
    def worker(offset):
        for step in range(12):
            fp,yaw=body(np.arange(10.,16.,.25)+offset+step*.1)
            assert r.contains(fp,yaw)
    with ThreadPoolExecutor(max_workers=4)as pool:list(pool.map(worker,[0.,3.,6.,9.]))
    assert r.cache_statistics['entries']<=8
