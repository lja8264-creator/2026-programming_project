"""Shortest routing must include permitted neighbour lanes, not lazy chords."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
from morai_navigation.planner_core import Planner


def fixture_map(folder, allowed=True, target_offset=3.5):
    # Both same-direction lanes lead forward, but switching requires permission.
    rows=[{'idx':'right','from_node_idx':'r0','to_node_idx':'r1',
           'points':[[float(x),0.,0.] for x in range(101)],
           'can_move_left_lane':allowed,'left_lane_change_dst_link_idx':'left'},
          {'idx':'left','from_node_idx':'l0','to_node_idx':'l1',
           'points':[[float(x),target_offset,0.] for x in range(101)]}]
    nodes=[{'idx':name,'point':[float(x),y,0.]} for name,x,y in
           [('r0',0,0),('r1',100,0),('l0',0,target_offset),('l1',100,target_offset)]]
    path=folder/'link_set.json';path.write_text(json.dumps(rows))
    path.with_name('node_set.json').write_text(json.dumps(nodes));return path


def test_permitted_lane_change_and_smooth_geometry(tmp_path):
    planner=Planner(fixture_map(tmp_path))
    xy,ids=planner.route([2.,0.,0.],[80.,3.5,0.])
    assert ids==['right','left']
    assert planner.last_lane_changes==[('right','left')]
    assert np.all(np.diff(xy[:,0])>0)
    assert xy[:,1].min()>=-1e-8 and xy[:,1].max()<=3.5+1e-8
    assert planner.last_distance_m<80.
    assert planner.last_distance_m>=math.hypot(78.,3.5)
    assert np.linalg.norm(np.diff(xy,axis=0),axis=1).max()<.5
    # A smooth generated transition must contain intermediate lateral positions.
    assert np.count_nonzero((xy[:,1]>.2)&(xy[:,1]<3.3))>20


def test_forbidden_lane_change_remains_unreachable(tmp_path):
    planner=Planner(fixture_map(tmp_path,allowed=False))
    assert planner.lane_change_edges==0
    with pytest.raises(ValueError,match='No directed route'):
        planner.route([2.,0.,0.],[80.,3.5,0.])


def test_wrong_side_neighbour_rejected(tmp_path):
    planner=Planner(fixture_map(tmp_path,target_offset=-3.5))
    assert planner.lane_change_edges==0


def test_lane_change_disable_switch(tmp_path):
    planner=Planner(fixture_map(tmp_path),allow_lane_changes=False)
    assert planner.lane_change_edges==0


def test_real_katri_straight_route_regression():
    folder=Path(__file__).resolve().parents[1]/'src/morai_navigation/maps/katri'
    # Captured vehicle position and the user's nearby forward destination.
    start=[16.338037490844727,1104.906982421875,math.radians(61.40)]
    goal=[133.71237182617188,1348.0849609375,.7639419654111842]
    old=Planner(folder/'link_set.json',allow_lane_changes=False)
    old_xy,old_ids=old.route(start,goal)
    planner=Planner(folder/'link_set.json')
    xy,ids=planner.route(start,goal)
    assert old_ids[1]=='A219BS010669'  # former left detour
    assert ids[1]=='A219BS010670'      # permitted straight junction
    assert planner.last_lane_changes==[('A219BS010404','A219BS010403')]
    assert planner.last_distance_m<old.last_distance_m-50.
    assert planner.last_distance_m==pytest.approx(271.55,abs=.2)
    assert np.linalg.norm(np.diff(xy,axis=0),axis=1).max()<.5
