import numpy as np
from morai_navigation.lattice_core import driving_plan
from morai_navigation.lattice_road import LatticeRoad
from test_lattice_planner import reference,rows,obstacle
from morai_navigation.data_hold import DataHold


def test_clear_route_shows_gray_previews_without_lattice_boundary_rejections():
    r=driving_plan(reference(),[5.,-.49,.07,0.],[],LatticeRoad(rows(False),['a']))
    assert not r['blocked'] and not r['avoidance_active']
    assert len(r['paths'])==7 and all(p['preview'] for p in r['paths'])
    assert np.allclose(r['selected']['xy'][:,1],0.)


def test_side_object_does_not_activate_avoidance_but_route_obstacle_does():
    road=LatticeRoad(rows(),['a'])
    side=driving_plan(reference(),[5.,0.,0.,0.],[obstacle(y=-8.)],road)
    assert not side['avoidance_active'] and not side['blocked']
    ahead=driving_plan(reference(),[5.,0.,0.,0.],[obstacle()],road)
    assert ahead['avoidance_active'] and not ahead['blocked']
    assert ahead['selected']['offset']==3.5
    wall=driving_plan(reference(),[5.,0.,0.,0.],[obstacle(width=20.)],road)
    assert wall['blocked']


def test_hold_requires_two_new_scans_and_continuous_clear_interval():
    h=DataHold();assert not h.interrupted(10.,False)
    assert h.interrupted(10.,True)
    assert not h.ready(10.1,(1,0))
    assert not h.ready(10.5,(1,0))  # Same scan is not evidence of recovery.
    assert h.ready(10.51,(2,0))
    assert not h.waiting(10.6)


def test_repeated_delay_cannot_extend_hold_indefinitely():
    h=DataHold();h.interrupted(10.,True);h.ready(10.1,(1,0))
    h.interrupted(10.2,False)
    assert not h.ready(10.3,(2,0))
    assert not h.ready(11.6,(3,0))
    assert not h.waiting(11.7)


def test_wider_candidate_can_clear_obstacle_that_blocks_old_fan():
    from morai_navigation.lattice_core import LatticeConfig
    lanes=[{'idx':'a','points':[[-10.,0.,0.],[100.,0.,0.]],'width_start':5.,'width_end':5.,'can_move_left_lane':True,'left_lane_change_dst_link_idx':'b'},
           {'idx':'b','points':[[-10.,5.,0.],[100.,5.,0.]],'width_start':5.,'width_end':5.}]
    road=LatticeRoad(lanes,['a']);obs=[obstacle(x=30.,width=4.2)]
    old=driving_plan(reference(),[5.,0.,0.,0.],obs,road,LatticeConfig(offsets=(-3.5,-2.,-1.,0.,1.,2.,3.5),lateral_refinement=False))
    wider=driving_plan(reference(),[5.,0.,0.,0.],obs,road)
    assert old['blocked']
    assert not wider['blocked'] and 3.5<wider['selected']['offset']<=5.25
    # A wider display fan must not authorize driving beyond mapped road space.
    narrow=driving_plan(reference(),[5.,0.,0.,0.],obs,LatticeRoad(rows(False),['a']))
    assert narrow['blocked']


def test_close_front_vehicle_blocks_outer_fans_before_they_spread():
    from morai_navigation.lattice_core import LatticeConfig,plan
    road=LatticeRoad(rows(),['a'])
    close=plan(reference(),[5.,0.,0.,0.],[obstacle(x=14.2,width=1.53)],road)
    assert close['blocked']
    assert all(p['obstacle_blocked'] for p in close['paths'])
    distant=plan(reference(),[5.,0.,0.,0.],[obstacle(x=30.)],road)
    assert any(p['reason']=='road boundary' and not p['obstacle_blocked'] for p in distant['paths'])


def test_longitudinal_goal_station_is_not_arrival_in_parallel_lane():
    r=driving_plan(reference(),[80.5,3.5,0.,0.],[],LatticeRoad(rows(),['a']))
    assert not r['finished'] and r['blocked']
