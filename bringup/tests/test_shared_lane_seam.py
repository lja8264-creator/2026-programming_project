"""Shared lane markings resolve an interior metadata crack, never road edges."""
import copy,json,math
from pathlib import Path
import numpy as np
import pytest
from morai_common.collision import collides
from morai_navigation.lattice_core import LatticeConfig
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.road_corridor import LaneChangeBridges


def lanes():
    return dict(a=dict(idx='a',points=[[0.,0.,0.],[30.,0.,0.]],road_id='same',
        width_start=3.5,width_end=3.5,can_move_left_lane=True,left_lane_change_dst_link_idx='b',lane_mark_left=['shared']),
        b=dict(idx='b',points=[[0.,3.9,0.],[30.,3.9,0.]],road_id='same',
        width_start=3.5,width_end=3.5,can_move_right_lane=True,right_lane_change_dst_link_idx='a',lane_mark_right=['shared']))


def test_shared_boundary_pair_covers_only_its_interior_and_keeps_collision_checks():
    links=lanes();bridge=LaneChangeBridges(links,{'a','b'})
    points=np.array([[10.,1.95],[10.,-2.],[10.,5.9]])
    assert bridge.contains(points,np.zeros(3)).tolist()==[True,False,False]
    assert not bridge.contains(points[:1],np.array([math.pi]))[0]
    road=LatticeRoad(list(links.values()),['a'])
    assert road.contains(points[:1,None,:],np.zeros(1))
    assert not road.contains(points[1:,None,:],np.zeros(2))
    obstacle=dict(center=np.array([10.,1.95,1.]),size=np.array([1.,1.,2.]),yaw=0.)
    assert collides(points[:1],np.zeros(1),[obstacle],LatticeConfig())


@pytest.mark.parametrize('change',['no_marks','wrong_side','different_road','no_reciprocal','no_permission','ambiguous','opposing'])
def test_unverified_pairs_keep_original_gap_threshold(change):
    links=lanes()
    if change=='no_marks':links['b']['lane_mark_right']=[]
    elif change=='wrong_side':links['b']['lane_mark_right']=[];links['b']['lane_mark_left']=['shared']
    elif change=='different_road':links['b']['road_id']='other'
    elif change=='no_reciprocal':links['b']['right_lane_change_dst_link_idx']='c'
    elif change=='no_permission':links['b']['can_move_right_lane']=False
    elif change=='ambiguous':links['a']['lane_mark_right']=['shared']
    else:links['b']['opp_traffic']=True
    bridge=LaneChangeBridges(links,{'a','b'})
    assert not bridge.contains(np.array([[10.,1.95]]),np.zeros(1))[0]


def test_shared_ids_do_not_override_direction_or_longitudinal_overlap():
    links=lanes();links['b']['points']=[[30.,3.9,0.],[0.,3.9,0.]]
    assert not LaneChangeBridges(links,{'a','b'}).contains(np.array([[10.,1.95]]),np.zeros(1))[0]
    links=lanes();links['b']['points']=[[40.,3.9,0.],[70.,3.9,0.]]
    assert not LaneChangeBridges(links,{'a','b'}).contains(np.array([[10.,1.95]]),np.zeros(1))[0]
    assert not LaneChangeBridges(lanes(),{'a'}).contains(np.array([[10.,1.95]]),np.zeros(1))[0]


def test_malformed_ids_permissions_and_remote_shared_metadata_cannot_expand_road():
    links=lanes();links['a']['lane_mark_left']='LA000a';links['b']['lane_mark_right']='LA000b'
    assert not LaneChangeBridges(links,{'a','b'}).contains(np.array([[10.,1.95]]),np.zeros(1))[0]
    links=lanes();links['b']['can_move_right_lane']='false'
    assert not LaneChangeBridges(links,{'a','b'}).contains(np.array([[10.,1.95]]),np.zeros(1))[0]
    links=lanes();links['b']['points']=[[0.,20.,0.],[30.,20.,0.]]
    assert not LaneChangeBridges(links,{'a','b'}).contains(np.array([[10.,10.]]),np.zeros(1))[0]
    links=lanes();links['b']['points']=[[0.,-3.9,0.],[30.,-3.9,0.]]
    assert not LaneChangeBridges(links,{'a','b'}).contains(np.array([[10.,-1.95]]),np.zeros(1))[0]


def test_recorded_katri_front_corner_is_between_marked_adjacent_lanes():
    root=Path(__file__).resolve().parents[1]
    rows=json.loads((root/'src/morai_navigation/maps/katri/link_set.json').read_text())
    route=['LN000000','LN000007','A219BS010435'];road=LatticeRoad(rows,route)
    point=np.array([[[180.91750619,1602.48848003]]]);yaw=np.array([-.7184260162679124])
    stripped=copy.deepcopy(rows)
    for row in stripped:row['lane_mark_left']=[];row['lane_mark_right']=[]
    old=LatticeRoad(stripped,route)
    assert not old.contains(point,yaw)
    assert road.contains(point,yaw) and road.clearance(point,yaw)[0,0]>=0.
    assert road.allowed_links==old.allowed_links
    # Move well outside either exterior lane edge: a shared interior quad does
    # not grant these outer-road positions permission to drive.
    outside=np.array([[[175.,1598.]],[[186.,1607.]]])
    assert all(not road.contains(part[None,:,:],yaw) for part in outside)
