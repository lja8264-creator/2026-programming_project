"""Current Stage2 proposals cannot claim a stale advisory endpoint is farther."""
import copy
from concurrent.futures import Future
import numpy as np
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_core import projection


class Road:
    def contains(self,p,y):return True


class Worker:
    def submit(self,*args,**kwargs):return Future()


def object_at(x):return dict(id=1,center=np.array([x,0.,1.]),size=np.array([2.,1.8,1.]),yaw=0.)


def test_stale_nonzero_advisory_is_rebuilt_to_current_horizon_before_avoidance():
    ref=np.c_[np.arange(0.,150.,.25),np.zeros(600)];cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    pose=np.array([4.,0.,0.,6.]);objects=[object_at(42.)]
    e=LocalRouteSelector(ref,Road(),cfg,turn_executor=Worker())
    result=inspect_candidates(np.zeros(4),objects,cfg,ref,reference_source='GLOBAL_PATH')
    # The old -1.3m curve ends at35m and cannot be evidence about39m.
    assert result['paths'][2]['xy'][-1,0]==35.
    output=e.update(result,pose,objects,0.,1);p=output['path']
    assert result['global_path_safety']['blocked'] and p is not None
    assert abs(p['offset'])>=2.6 and p['xy'][-1,0]==39. and p['end_station']==39.
    assert not p.get('window_limited') and e.validate(p,pose,objects)==(True,'VALIDATED')
    i=int(np.argmin(abs(p['xy'][:,0]-5.)));following=np.r_[p['xy'][i],p['yaw'][i],6.]
    station,_,_,_=projection(ref,following)
    kept=e.committed(following,objects,station,35.)
    assert kept is not None and kept['xy'][-1,0]>=39.9
    assert not kept.get('window_limited') and e.validate(kept,following,objects)==(True,'VALIDATED')


def test_new_nonzero_terminal_proposal_cannot_move_the_real_goal():
    ref=np.c_[np.arange(0.,38.01,.25),np.zeros(153)];cfg=InspectionConfig(front=3.5,rear=1.2,half_width=1.05)
    pose=np.array([4.,0.,0.,2.]);objects=[object_at(25.)]
    result=inspect_candidates(np.zeros(4),objects,cfg,ref,reference_source='GLOBAL_PATH')
    assert result['reference']['horizon_m']==35. and result['paths'][0]['xy'][-1,1]!=0.
    e=LocalRouteSelector(ref,Road(),cfg);output=e.update(result,pose,objects,0.,1)
    if output['path'] is not None:
        np.testing.assert_allclose(output['path']['xy'][-1],ref[-1],rtol=0.,atol=1e-9)
    else:assert output['speed_mps']==0.


def test_same_pose_current_window_uses_unchanged_shared_candidate_geometry():
    ref=np.c_[np.arange(0.,150.,.25),np.zeros(600)];cfg=InspectionConfig();pose=np.zeros(4);objects=[object_at(25.)]
    e=LocalRouteSelector(ref,Road(),cfg);result=inspect_candidates(pose,objects,cfg,ref,reference_source='GLOBAL_PATH');before=copy.deepcopy(result['paths'])
    output=e.update(result,pose,objects,0.,1);p=output['path'];original=next(a for a in before if abs(a['offset_m']-p['offset'])<1e-9)
    np.testing.assert_allclose(p['xy'],original['xy'],rtol=0.,atol=1e-10)
    np.testing.assert_allclose(p['yaw'],original['yaw'],rtol=0.,atol=1e-10)
    assert p['end_station']==35.
