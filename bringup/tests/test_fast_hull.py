import numpy as np
import pytest
from scipy.spatial import ConvexHull, QhullError
from morai_navigation.fast_hull import hull_indices


@pytest.mark.parametrize('offset', [0., 4122635.537])
def test_hull_preserves_original_extreme_vertices(offset):
    rng = np.random.default_rng(91)
    for scale in [1e-4, 1., 50.]:
        for _ in range(12):
            points = rng.normal(size=(150, 2))*scale + offset
            expected = ConvexHull(points-points.mean(axis=0)).vertices
            actual = hull_indices(points)
            assert set(actual) == set(expected)


def test_float32_proposal_cannot_drop_small_outward_point():
    points = np.array([[0., 0.], [1., 0.], [1.+1e-10, .5], [1., 1.], [0., 1.]])
    assert 2 in hull_indices(points)


def test_collinear_observation_keeps_existing_qhull_failure_contract():
    with pytest.raises(QhullError):
        hull_indices(np.array([[0., 0.], [1., 0.], [2., 0.]]))
