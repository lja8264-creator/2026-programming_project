"""A fully proved return can replace an expiring path without debounce stop."""
import numpy as np
from test_swept_rejoin import scene,update


def test_expiring_prefix_selects_fresh_full_join_without_waiting_to_stop():
    core,pose,objects=scene();core.continuous_return_enabled=True
    result,out=update(core,pose,objects,0.,1)
    assert result['priority_global_return']['continuity_return']
    assert out['state']=='RETURN_GLOBAL' and out['path']['swept_rejoin']
    assert core.validate(out['path'],pose,core.rejoin_objects(objects))[0]
    assert out['speed_mps']>0


def test_occupied_join_never_gets_continuity_permission():
    core,pose,objects=scene();core.continuous_return_enabled=True
    wall=dict(id=8,center=np.array([28.,0.,1.]),size=np.array([2.,40.,2.]),yaw=0.)
    result,out=update(core,pose,objects+[wall],0.,1)
    assert not result['priority_global_return']['continuity_return']
    assert not result['priority_global_return']['confirmed']


def test_invalid_scene_does_not_get_continuity_permission():
    from morai_navigation.lattice_inspection import inspect_candidates
    core,pose,objects=scene();core.continuous_return_enabled=True
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH');result['input_valid']=False
    out=core.update(result,pose,objects,0.,1)
    assert out['path']is None and out['state']=='STOPPED'


def test_immediate_return_does_not_wait_for_long_active_path_to_expire():
    core,pose,objects=scene();core.immediate_safe_return_enabled=True
    core.road.contains=lambda points,yaw: True
    x=np.arange(18.,78.,.25)
    core.active.update(xy=np.c_[x,np.full(len(x),3.8)],yaw=np.zeros(len(x)),end_station=x[-1])
    result,out=update(core,pose,objects,0.,1)
    assert result['priority_global_return']['immediate_safe_return']
    assert out['state']=='RETURN_GLOBAL' and out['path']['swept_rejoin']
    assert core.validate(out['path'],pose,core.rejoin_objects(objects))[0]
    assert result['priority_global_return']['confirmed_scans']<3


def test_immediate_return_cannot_override_new_blocker_or_missing_input():
    from morai_navigation.lattice_inspection import inspect_candidates
    core,pose,objects=scene();core.immediate_safe_return_enabled=True
    wall=dict(id=8,center=np.array([28.,0.,1.]),size=np.array([2.,40.,2.]),yaw=0.)
    result,out=update(core,pose,objects+[wall],0.,1)
    assert not result['priority_global_return']['immediate_safe_return']
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    result['input_valid']=False
    assert core.update(result,pose,objects,.2,2)['path'] is None


def test_immediate_return_still_prepares_speed_before_tight_join(monkeypatch):
    core,pose,objects=scene();core.immediate_safe_return_enabled=True
    core.road.contains=lambda points,yaw: True
    x=np.arange(18.,78.,.25)
    core.active.update(xy=np.c_[x,np.full(len(x),3.8)],yaw=np.zeros(len(x)),end_station=x[-1])
    pose[3]=1.
    monkeypatch.setattr('morai_navigation.local_route_core.local_speed_limit',lambda *a,**kw:.36)
    result,out=update(core,pose,objects,0.,1)
    assert result['swept_global_rejoin']['valid']
    assert not result['priority_global_return']['immediate_safe_return']
    assert not out['path'].get('swept_rejoin',False)
    assert np.allclose(out['path']['xy'][:,1],3.8)
    assert 0.<out['speed_mps']<=.1
