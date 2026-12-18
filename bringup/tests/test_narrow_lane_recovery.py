import numpy as np
from morai_navigation.lattice_core import LatticeConfig,plan,driving_plan,collides,vehicle_samples
from morai_navigation.lattice_road import LatticeRoad
from test_lattice_planner import reference,rows


def test_stopped_lane_edge_pose_gets_checked_low_speed_alignment_path():
    road=LatticeRoad(rows(),['a']);pose=np.array([5.,3.568,.152,0.])
    obs=[{'center':np.array([16.,.92]),'size':np.array([4.067,1.538]),'yaw':.438},
         {'center':np.array([22.5,1.22]),'size':np.array([4.04,1.092]),'yaw':.343}]
    cfg=LatticeConfig(horizon=25.)
    assert plan(reference(),pose,obs,road,cfg)['blocked']
    r=driving_plan(reference(),pose,obs,road,cfg,avoiding=True)
    assert not r['blocked']
    p=r['selected'];assert p['slow_recovery'] and len(r['paths'])==7
    fine=LatticeConfig(step=.1)
    assert not collides(p['xy'],p['yaw'],obs,fine)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p['xy'],axis=0),axis=1))]
    assert road.contains(vehicle_samples(p['xy'],p['yaw'],fine,.25*np.clip(arc/5.,0.,1.)),p['yaw'])
    assert np.max(np.abs(np.gradient(p['yaw'],arc)))<=fine.max_curvature
    fast=pose.copy();fast[3]=30/3.6
    assert driving_plan(reference(),fast,obs,road,cfg,avoiding=True)['blocked']
