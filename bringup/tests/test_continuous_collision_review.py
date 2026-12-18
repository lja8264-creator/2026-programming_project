"""Independent boundary cases for the opt-in continuous polygon collision path."""
from dataclasses import replace
import math

import numpy as np
import pytest

from morai_common.collision import collision_mask, _sampled_collision_mask
from morai_common.safety import VehicleEnvelope
from morai_navigation.candidate_collision import candidate_obstacle_hits


def box(center, length=.3, width=.3, yaw=0., **extra):
    center = np.asarray(center, float)
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    corners = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    polygon = corners*np.array([length, width])/2 @ rotation.T + center
    return dict(id=7, center=np.r_[center, 1.], size=np.array([length, width, 1.]),
                yaw=yaw, polygon=polygon, **extra)


def precise_cfg(**kwargs):
    return VehicleEnvelope(continuous_polygon_sweep=True, **kwargs)


@pytest.mark.parametrize('radius', [10., 100.])
def test_constant_curvature_center_sagitta_is_included(radius):
    from morai_common.continuous_collision import continuous_collision_mask
    cfg = precise_cfg(step=.25)
    angle = .25/radius
    yaw = np.array([-angle/2, angle/2])
    xy = np.c_[radius*np.sin(yaw), radius*(1.-np.cos(yaw))]
    # At the midpoint the padded outer front corner lies outside the hull of
    # all eight endpoint corners. Translation of the axle follows an arc too.
    midpoint_corner = np.array([cfg.front+cfg.margin, -cfg.half_width-cfg.margin])
    normal = midpoint_corner-np.array([0., radius])
    normal /= np.linalg.norm(normal)
    body_radius = math.hypot(cfg.front+cfg.margin, cfg.half_width+cfg.margin)
    rotation_only = body_radius*(1.-math.cos(angle/2))
    full_corner_radius = np.linalg.norm(midpoint_corner-np.array([0., radius]))
    hull_gap = full_corner_radius*(1.-math.cos(angle/2))
    assert hull_gap > rotation_only
    inward = (hull_gap-rotation_only)/4
    inner_face = midpoint_corner-normal*inward
    obstacle = box(inner_face+.15*normal, yaw=math.atan2(normal[1], normal[0]))
    assert not continuous_collision_mask(xy[:1], yaw[:1], [obstacle], cfg).any()
    assert not continuous_collision_mask(xy[1:], yaw[1:], [obstacle], cfg).any()
    assert continuous_collision_mask(np.zeros((1, 2)), np.zeros(1), [obstacle], cfg).any()
    mask = continuous_collision_mask(xy, yaw, [obstacle], cfg)
    assert mask[0], 'A midpoint arc hit must be reported at the segment start'


def test_thin_polygon_between_disjoint_sampled_footprints_is_not_missed():
    from morai_common.continuous_collision import continuous_collision_mask
    cfg = precise_cfg(front=.02, rear=.02, half_width=.02, margin=0., step=.25)
    xy = np.array([[0., 0.], [1., 0.]])
    yaw = np.zeros(2)
    obstacle = box([.5, 0.], length=.02, width=.3)
    for index in (0, 1):
        assert not continuous_collision_mask(xy[index:index+1], yaw[index:index+1], [obstacle], cfg).any()
    mask, hits = continuous_collision_mask(xy, yaw, [obstacle], cfg, return_obstacles=True)
    assert hits.tolist() == [True]
    assert mask[0]


@pytest.mark.parametrize('offset, expected', [(-.01, True), (.01, False)])
def test_single_pose_keeps_the_margin_thin_wall_floor_and_extra_padding(offset, expected):
    from morai_common.continuous_collision import continuous_collision_mask
    cfg = precise_cfg(step=.25)
    # Physical 0.02m wall half-width plus the 0.14m minimum-width padding,
    # 0.35m measurement padding and 0.25m body margin remain unchanged.
    boundary = cfg.half_width+cfg.margin+.15+.35
    obstacle = box([1., boundary+offset], length=4., width=.02, extra_padding=.35)
    mask = continuous_collision_mask(np.zeros((1, 2)), np.zeros(1), [obstacle], cfg)
    assert bool(mask[0]) is expected


def test_initial_overlap_cannot_hide_new_occupation_in_the_first_segment():
    cfg = precise_cfg(front=.2, rear=.2, half_width=.1, margin=0., step=.25)
    xy = np.array([[0., 0.], [1., 0.], [2., 0.]])
    yaw = np.zeros(3)
    obstacle = box([.3, 0.])
    hits, initial, mask = candidate_obstacle_hits(xy, yaw, np.zeros(4), [obstacle], cfg, return_mask=True)
    assert initial.tolist() == [True]
    assert hits.tolist() == [True], 'New object area is entered before sample 1'
    assert mask[0]


@pytest.mark.parametrize('radius', [100., 3.7])
def test_curve_leaving_a_rear_overlap_does_not_reenter_a_sagitta_start_cap(radius):
    cfg = precise_cfg(step=.25)
    station = np.arange(0., 1.01, .25)
    yaw = station/radius
    xy = np.c_[radius*np.sin(yaw), radius*(1.-np.cos(yaw))]
    # Some of this wall is behind the old padded rear edge. Every actual
    # body pose moves forwards away from it; an artificial start cap is not
    # newly occupied space for the advisory initial-overlap policy.
    obstacle = box([-1.45, 0.], length=.3, width=.4)
    hits, initial, _ = candidate_obstacle_hits(xy, yaw, np.zeros(4), [obstacle], cfg, return_mask=True)
    assert initial.tolist() == [True]
    assert hits.tolist() == [False]


def test_yaw_wrap_uses_the_short_rotation_without_sweeping_the_opposite_side():
    from morai_common.continuous_collision import continuous_collision_mask
    cfg = precise_cfg()
    xy = np.zeros((2, 2))
    yaw = np.radians([179., -179.])
    obstacle = box([3.5, 0.])
    assert not continuous_collision_mask(xy, yaw, [obstacle], cfg).any()


def test_duplicate_star_vertices_cannot_hide_a_padded_convex_hull_collision():
    from morai_common.continuous_collision import _convex_polygon, _hull, _sweep_distances2
    angles = np.arange(5)*4*math.pi/5
    star = np.repeat(np.c_[np.cos(angles), np.sin(angles)], 2, axis=0)
    # Repeating every vertex inserts zero-length edges between every pair of
    # genuine star edges. Local-turn and winding tests must normalize these
    # before accepting the observed polygon as already convex and ordered.
    normal = np.array([math.cos(math.pi/5), math.sin(math.pi/5)])
    tangent = np.array([-normal[1], normal[0]])
    edge_middle = math.cos(math.pi/5)*normal
    square = edge_middle+.02*normal + np.array([
        [-.002, -.002], [.002, -.002], [.002, .002], [-.002, .002],
    ]) @ np.stack([normal, tangent])
    points = np.concatenate([square, square])[None, :, :]
    expected = _sweep_distances2(points, _hull(star))
    actual = _sweep_distances2(points, _convex_polygon(star))
    assert np.allclose(expected, [.018**2], atol=1e-12)
    assert np.allclose(actual, expected, atol=1e-12)
    assert actual[0] <= .1**2, 'The original 0.1m padding must still collide'


@pytest.mark.parametrize('motion', [dict(velocity=np.array([0., -1.])),
                                  dict(velocity_uncertainty=.4),
                                  dict(turn_rate=.2)])
def test_mixed_dynamic_and_unmeasured_objects_keep_the_legacy_safety_model(motion):
    from morai_common.continuous_collision import continuous_collision_mask
    cfg = precise_cfg(step=.25)
    xy = np.array([[0., 0.], [.25, 0.], [.5, 0.]])
    yaw = np.zeros(3)
    times = np.array([0., .5, 1.])
    # This static polygon is clear with the true margin and blocked solely by
    # the old all-axis sample-step approximation. A dynamic neighbor must not
    # switch its algorithm back, while its own prediction remains unchanged.
    static = box([1., 1.65])
    dynamic = box([1., 1.9], **motion)
    unmeasured = box([1., -1.6])
    unmeasured.pop('polygon')
    objects = [dynamic, static, unmeasured]
    static_mask, static_hits = continuous_collision_mask(xy, yaw, [static], cfg, return_obstacles=True)
    assert not static_hits.any()
    assert _sampled_collision_mask(xy, yaw, [static], cfg).any()
    legacy_mask, legacy_hits = _sampled_collision_mask(xy, yaw, [dynamic, unmeasured], cfg,
                                                     times, .25, True)
    combined, hits = collision_mask(xy, yaw, objects, cfg, times, .25, True)
    assert np.array_equal(combined, static_mask | legacy_mask)
    assert np.array_equal(hits, [legacy_hits[0], static_hits[0], legacy_hits[1]])
    legacy_cfg = replace(cfg, continuous_polygon_sweep=False)
    assert np.array_equal(collision_mask(xy, yaw, objects, legacy_cfg, times, .25),
                          _sampled_collision_mask(xy, yaw, objects, cfg, times, .25))
