"""The faster integer-grid grouping must retain exactly the same observations."""
import numpy as np
import pytest
import morai_lidar_perception.detection_core as core


@pytest.mark.parametrize('seed',[1,7,123])
def test_grid_indices_are_exact_numpy_first_indices_including_duplicates(seed):
    rng=np.random.default_rng(seed);keys=rng.integers(-30,30,(5000,2))
    keys[200:600]=keys[:400]
    _,expected=np.unique(keys,axis=0,return_index=True)
    np.testing.assert_array_equal(core.grid_first_indices(keys),expected)
    assert core.grid_first_indices(np.empty((0,2),int)).size==0


def test_support_observations_bit_identical_to_previous_grouping(monkeypatch):
    rng=np.random.default_rng(42);points=rng.normal(size=(3000,3))
    actual=core.support_vertices(points)
    monkeypatch.setattr(core,'grid_first_indices',lambda keys:np.unique(keys,axis=0,return_index=True)[1])
    np.testing.assert_array_equal(actual,core.support_vertices(points))
