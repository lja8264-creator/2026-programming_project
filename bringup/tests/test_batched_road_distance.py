"""Batch endpoint/edge distances preserve the old exact road-overlap policy."""
import numpy as np
import pytest
from scipy.spatial import ConvexHull
import morai_navigation.offroad_comfort_filter as module


def legacy(a,b,polygon):
    edge=np.roll(polygon,-1,axis=0)-polygon;edges=np.vstack((edge,b-a))
    axes=np.c_[-edges[:,1],edges[:,0]];axes=axes[np.any(axes!=0.,axis=1)]
    p=polygon@axes.T;s=np.asarray([a,b])@axes.T
    if not np.any((p.max(axis=0)<s.min(axis=0))|(s.max(axis=0)<p.min(axis=0))):return 0.
    distance=float(np.min(module._point_segment_distance2(polygon,a,b)))
    for start,end in zip(polygon,np.roll(polygon,-1,axis=0)):
        distance=min(distance,float(np.min(module._point_segment_distance2(np.asarray([a,b]),start,end))))
    return distance


@pytest.mark.parametrize('seed',[1,7,123])
def test_random_convex_polygons_match_legacy_distances(seed):
    rng=np.random.default_rng(seed)
    for index in range(150):
        points=rng.normal(size=(30,2))*rng.uniform(.01,20.)
        polygon=points[ConvexHull(points).vertices]
        offset=np.array([1e6,-2e6])if index%3==0 else np.zeros(2)
        polygon+=offset;a,b=rng.normal(size=(2,2))*30.+offset
        assert module._segment_polygon_distance2(a,b,polygon)==pytest.approx(legacy(a,b,polygon),rel=1e-12,abs=1e-10)


@pytest.mark.parametrize('a,b', [([0.,0.],[0.,0.]),([1.,0.],[1.,2.]),([-2.,0.],[2.,0.]),([2.,2.],[3.,3.])])
def test_touching_crossing_and_zero_length_edges_keep_same_decision(a,b):
    polygon=np.array([[-1.,-1.],[1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])
    a,b=np.array(a),np.array(b)
    assert module._segment_polygon_distance2(a,b,polygon)==pytest.approx(legacy(a,b,polygon),abs=1e-12)
