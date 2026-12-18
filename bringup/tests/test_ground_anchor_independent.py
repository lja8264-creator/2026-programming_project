"""Independent counterexamples for ground-anchor and sparse-column changes.

These are pure geometry tests and never create ROS nodes or network clients.
"""
from dataclasses import replace

import numpy as np
import pytest

from morai_lidar_perception.canonical_occupancy import occupied_geometry
from morai_lidar_perception.detection_core import Config, clusters, detect, fit_ground


def patch(xlim, ylim, shape, height):
    x, y = np.meshgrid(np.linspace(*xlim, shape[0]), np.linspace(*ylim, shape[1]))
    z = height(x, y)
    return np.column_stack((x.ravel(), y.ravel(), z.ravel()))


@pytest.mark.parametrize('road_start,road_shape,top_end,top_half_width,top_shape,slope', [
    (12., (75, 50), 9., 1.2, (36, 20), .055),
    (12.5, (60, 40), 12., 1.6, (80, 40), .045),
])
def test_raised_sloped_platform_with_expected_intercept_is_not_ground(
        road_start, road_shape, top_end, top_half_width, top_shape, slope):
    """A pitched platform can extrapolate to ground_z without being road.

    Its own observations exceed the full-cloud minimum support ratio, so a
    count-only support check adds no evidence beyond the contaminated anchor.
    The actual road is flat and has substantially more observations.
    """
    road = patch((road_start, 35.), (-8., 8.), road_shape, lambda x, y: np.full_like(x, -.5))
    platform = patch((4., top_end), (-top_half_width, top_half_width), top_shape,
                     lambda x, y: -.5+slope*x)
    points = np.vstack((road, platform))
    config = Config(ground_z=-.5, x_max=50., adaptive_clustering=True)
    baseline = detect(points, replace(config, ground_anchor_enabled=False))
    current = detect(points, config)
    assert baseline.valid and current.valid
    assert baseline.objects and np.count_nonzero(baseline.obstacle_points[:, 0] < 10.) > 500
    assert current.objects, 'The anchor erased an elevated sloped platform'
    assert np.count_nonzero(current.obstacle_points[:, 0] < 10.) > 500


@pytest.mark.parametrize('height', [.20, .35, .60])
def test_flat_raised_obstacle_keeps_its_points(height):
    road = patch((4., 35.), (-8., 8.), (100, 70), lambda x, y: np.full_like(x, -.5))
    top = patch((6., 8.), (-1., 1.), (16, 16), lambda x, y: np.full_like(x, -.5+height))
    result = detect(np.vstack((road, top)), Config(ground_z=-.5, adaptive_clustering=True))
    assert result.valid
    assert np.count_nonzero(np.isclose(result.obstacle_points[:, 2], -.5+height)) > 100
    assert result.objects


def test_supported_sloping_road_preserves_vertical_car_returns():
    road = patch((4., 35.), (-8., 8.), (100, 70), lambda x, y: -.5+.04*x)
    car = np.array([[x, y, -.5+.04*x+height]
                    for x in np.linspace(15., 19., 20)
                    for y in (-1., 1.) for height in (.4, 1., 1.6)])
    result = detect(np.vstack((road, car)), Config(ground_z=-.5, adaptive_clustering=True))
    assert result.valid and result.objects
    assert np.max(np.abs(result.plane[:2] - np.array([-.04, 0.])/np.sqrt(1+.04**2))) < 1e-6
    assert len(result.obstacle_points) == len(car)


def test_two_return_post_produces_finite_canonical_occupancy():
    points = np.array([[30., 0., .3], [30.05, 0., 1.3]])
    objects = clusters(points, Config(adaptive_clustering=True), np.array([0., 0., 1., 0.]))
    assert len(objects) == 1
    item = objects[0]
    track = dict(item, yaw=0., cov=np.diag([.01, .01, 1., 1.]))
    _, _, _, polygon, uncertainty, _, _, partial = occupied_geometry(track)
    assert partial and uncertainty > 0.
    assert np.isfinite(polygon).all() and len(polygon) >= 3
    assert np.ptp(polygon[:, 0]) >= .05 and np.ptp(polygon[:, 1]) > 0.


@pytest.mark.parametrize('field', ['ground_anchor_x_max', 'ground_anchor_half_width'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), -1., 0.])
def test_anchor_bounds_reject_nonfinite_or_nonpositive_values(field, value):
    with pytest.raises(ValueError):
        Config(**{field: value}).validate()


def test_undersized_near_patch_does_not_override_well_supported_ground():
    road = patch((12., 35.), (-8., 8.), (75, 50), lambda x, y: np.full_like(x, -.5))
    narrow = patch((4., 9.), (-.5, .5), (36, 8), lambda x, y: -.5+.055*x)
    plane = fit_ground(np.vstack((road, narrow)), Config(ground_z=-.5))
    assert plane is not None
    assert np.max(np.abs(plane-np.array([0., 0., 1., .5]))) < .01
