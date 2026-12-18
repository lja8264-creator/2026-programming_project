import numpy as np
from morai_navigation.lattice_core import LatticeConfig,driving_plan,vehicle_samples
from morai_navigation.lattice_road import LatticeRoad
from test_lattice_planner import reference,obstacle


def test_permitted_neighbor_lane_does_not_end_at_connector_flag():
    data=[{'idx':'a','points':[[-10.,0.,0.],[10.,0.,0.]],'from_node_idx':'a0','to_node_idx':'a1','can_move_left_lane':True,'left_lane_change_dst_link_idx':'b'},
          {'idx':'a2','points':[[10.,0.,0.],[60.,0.,0.]],'from_node_idx':'a1','to_node_idx':'a2','can_move_left_lane':False,'left_lane_change_dst_link_idx':'b2'},
          {'idx':'b','points':[[-10.,3.5,0.],[10.,3.5,0.]],'from_node_idx':'b0','to_node_idx':'b1'},
          {'idx':'b2','points':[[10.,3.5,0.],[60.,3.5,0.]],'from_node_idx':'b1','to_node_idx':'b2'}]
    road=LatticeRoad(data,['a','a2'])
    assert 'b2' in road.allowed_links
    xy=np.array([[25.,3.5]]);yaw=np.array([0.])
    assert road.contains(vehicle_samples(xy,yaw,LatticeConfig(),.25),yaw)
    assert not LatticeRoad(data,['a','a2'],False).contains(vehicle_samples(xy,yaw,LatticeConfig(),.25),yaw)
    data[0]['can_move_left_lane']=False
    assert 'b2' not in LatticeRoad(data,['a','a2']).allowed_links
    data[0]['can_move_left_lane']=True;data[3]['from_node_idx']='unconnected'
    assert 'b2' not in LatticeRoad(data,['a','a2']).allowed_links


def test_refined_lateral_target_finds_real_space_without_widening_road():
    data=[{'idx':'a','points':[[-10.,0.,0.],[100.,0.,0.]],'width_start':3.5,'width_end':3.5,'can_move_left_lane':True,'left_lane_change_dst_link_idx':'b'},
          {'idx':'b','points':[[-10.,3.25,0.],[100.,3.25,0.]],'width_start':3.,'width_end':3.}]
    road=LatticeRoad(data,['a']);pose=[5.,0.,0.,0.];obs=[obstacle(x=30.)]
    coarse=driving_plan(reference(),pose,obs,road,LatticeConfig(lateral_refinement=False))
    refined=driving_plan(reference(),pose,obs,road)
    assert coarse['blocked']
    assert not refined['blocked'] and 2.75<=refined['selected']['offset']<3.5
    assert len(refined['paths'])==7 and not refined['selected']['obstacle_blocked']
    p=refined['selected']
    assert road.contains(vehicle_samples(p['xy'],p['yaw'],LatticeConfig(),.25),p['yaw'])
    assert driving_plan(reference(),pose,obs,LatticeRoad(data,['a'],False))['blocked']
