import json
from pathlib import Path
import numpy as np
from morai_navigation.lattice_road import LatticeRoad


def rows(separation=3.54,permitted=True,opposite=False):
    a={'idx':'a','points':[[float(x),0.,0.] for x in range(31)],
       'width_start':3.5,'width_end':3.5,'can_move_left_lane':permitted,
       'left_lane_change_dst_link_idx':'b'}
    b={'idx':'b','points':[[float(x),separation,0.] for x in range(31)],'width_start':3.5,'width_end':3.5}
    if opposite:b['points'].reverse()
    return [a,b]


def at(road,x,y,yaw=0.):return road.contains(np.array([[[x,y]]]),np.array([yaw]))


def test_permitted_adjacent_lane_interiors_do_not_have_centimetre_cracks():
    road=LatticeRoad(rows(),['a','b'])
    assert at(road,15.,1.77)
    assert not at(road,15.,5.4)  # No expansion of the outer road edge.
    assert not at(road,-2.,1.77)  # No extension beyond the paired lane ends.


def test_bridges_exclude_nonpermitted_opposite_and_separated_roads():
    assert not at(LatticeRoad(rows(permitted=False),['a','b']),15.,1.77)
    assert not at(LatticeRoad(rows(opposite=True),['a','b']),15.,1.77)
    assert not at(LatticeRoad(rows(separation=5.),['a','b']),15.,2.5)
    assert not at(LatticeRoad(rows(),['a']),15.,1.77,np.pi)


def test_recorded_katri_lane_change_gap_is_inside_permitted_road():
    path=Path(__file__).resolve().parents[1]/'src/morai_navigation/maps/katri/link_set.json'
    road=LatticeRoad(json.loads(path.read_text()),['A219BS010403','A219BS010404'])
    # Real stopped scene: nearest lane tube was 1.7705m from the front corner
    # while each nominal lane half-width was 1.75m.
    assert at(road,132.5457824915153,1331.7773482841349,np.deg2rad(67.68166238198432))


def legacy_contains(road,points,heading):
    """Original full 16-neighbor predicate, including seams and heading gates."""
    _,idx=road.tree.query(points,k=min(16,len(road.a)))
    if idx.ndim==1:idx=idx[:,None]
    delta=points[:,None,:]-road.a[idx]
    t=np.clip(np.sum(delta*road.v[idx],axis=2)/road.l2[idx],0.,1.)
    distance=np.linalg.norm(road.a[idx]+t[:,:,None]*road.v[idx]-points[:,None,:],axis=2)
    forward=np.column_stack([np.cos(heading),np.sin(heading)])
    aligned=np.sum(road.direction[idx]*forward[:,None,:],axis=2)>.707
    inside=np.any((distance<=road.width[idx])&aligned,axis=1)
    missing=np.flatnonzero(~inside)
    if len(missing):inside[missing]=road.bridges.contains(points[missing],heading[missing])
    return inside


def test_fast_membership_preserves_full_search_at_boundaries_crossings_and_ties():
    data=rows()
    data.append(dict(idx='cross',points=[[15.,-10.,0.],[15.,10.,0.]],width_start=3.5,width_end=3.5))
    # Coincident segments with different widths exercise nearest-neighbor ties.
    data.extend(dict(idx=f'tie{i}',points=data[0]['points'],width_start=2.+i/20,width_end=2.+i/20) for i in range(20))
    road=LatticeRoad(data,[r['idx'] for r in data]);rng=np.random.default_rng(114)
    points=np.c_[rng.uniform(-3.,33.,600),rng.uniform(-12.,12.,600)]
    points=np.vstack([points,[[15.,1.75],[15.,1.77],[15.,5.29],[15.,5.3],[15.,0.]]])
    heading=rng.uniform(-np.pi,np.pi,len(points));expected=legacy_contains(road,points,heading)
    actual=np.array([road._contains_full(p[None,None,:],np.array([h])) for p,h in zip(points,heading)])
    assert np.array_equal(actual,expected)
    for start in range(0,len(points),30):
        p=points[start:start+30];h=heading[start:start+30]
        assert road.contains(p[:,None,:],h)==bool(expected[start:start+30].all())


def test_signed_clearance_preserves_allowed_lane_and_seam_boundaries():
    road=LatticeRoad(rows(),['a','b'])
    points=np.array([[[15.,0.]],[[15.,1.77]],[[15.,5.4]],[[15.,-2.]],[[15.,0.]]])
    heading=np.array([0.,0.,0.,0.,np.pi]);margin=road.clearance(points,heading).ravel()
    assert (margin[:2]>=0.).all() and (margin[2:]<0.).all()
    assert np.array_equal(margin>=0.,np.array([road.contains(p[None,:,:],np.array([h])) for p,h in zip(points,heading)]))
