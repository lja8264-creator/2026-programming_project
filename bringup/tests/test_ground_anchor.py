"""Recorded false-wall replay plus ground and sparse-column regressions.

The compressed fixture is the stationary MORAI PointCloud at original stamp
1793243582.425722624, translated by the configured lidar mount to base_link.
No point/height cropping, obstacle ID filters or collision margins are changed.
"""
from dataclasses import replace
from pathlib import Path
import math

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from morai_lidar_perception.detection_core import Config,detect,fit_ground,_ransac_ground,plane_distance,clusters


def recorded_config():return Config(ground_z=-.5,x_max=50.,adaptive_clustering=True)


def grid(xmin=4.,xmax=35.,ymin=-8.,ymax=8.,z=-.5,nx=100,ny=70,slope=0.):
    x,y=np.meshgrid(np.linspace(xmin,xmax,nx),np.linspace(ymin,ymax,ny))
    return np.column_stack([x.ravel(),y.ravel(),z+slope*x.ravel()+.01*y.ravel()])


def nearest(objects,position):return min(objects,key=lambda o:np.linalg.norm(o['center'][:2]-position))


def test_recorded_road_strip_is_removed_without_losing_localized_posts_or_car_footprint():
    cloud=np.load(Path(__file__).parent/'fixtures/ground_anchor_morai_stop.npz')['points'];cfg=recorded_config()
    before=detect(cloud,replace(cfg,ground_anchor_enabled=False,retain_vertical_pairs=False))
    after=detect(cloud,cfg)
    assert before.valid and after.valid
    assert before.plane[3]>.7 and abs(after.plane[3]-.512)<.01
    wall=nearest(before.objects,[32.914,-5.900])
    assert wall['size'][0]>7. and wall['point_count']==53
    low=wall['support_points'][wall['support_points'][:,2]<0.]
    assert len(low)==51
    assert np.max(np.abs(plane_distance(low,after.plane)))<cfg.ground_distance
    assert not any(30<o['center'][0]<35 and -8<o['center'][1]<-2 and o['size'][0]>5. for o in after.objects)
    for center in ([32.020,-9.748],[34.888,-10.391]):
        post=nearest(after.objects,center)
        assert np.linalg.norm(post['center'][:2]-center)<.1
        assert post['point_count']==2 and np.linalg.norm(post['size'][:2])<2*cfg.voxel_size
        assert post['size'][2]>.8
    old_car=nearest(before.objects,[26.344,-8.761]);new_car=nearest(after.objects,[26.344,-8.761])
    assert np.max(np.abs(old_car['size'][:2]-new_car['size'][:2]))<.05
    # Preserve the observed physical footprint under the EXISTING raw decoder's
    # 15cm obstacle padding; do not claim the 3D point classifications match.
    from morai_navigation.candidate_collision import occupied_polygon
    q=new_car['orientation'];ob=dict(center=new_car['center'],size=new_car['size'],yaw=2*math.atan2(q[2],q[3]),
        polygon=new_car['support_points'][ConvexHull(new_car['support_points'][:,:2]).vertices,:2],extra_padding=.15)
    padded=occupied_polygon(ob);hull=ConvexHull(padded)
    assert np.max(old_car['support_points'][:,:2]@hull.equations[:,:2].T+hull.equations[:,2])<1e-8


def test_tilted_road_anchor_follows_slope_and_keeps_clear_road_clear():
    road=grid(slope=.03);cfg=recorded_config();plane=fit_ground(road,cfg)
    assert plane is not None and np.max(np.abs(plane_distance(road,plane)))<1e-6
    result=detect(road,cfg)
    assert result.valid and not result.objects


def test_raised_pallet_cannot_become_road_anchor():
    road=grid();inside=(road[:,0]<=10.)&(abs(road[:,1])<=3.5)
    road[inside,2]=-.25
    cfg=recorded_config();near=road[(road[:,0]>=cfg.body_x_max)&(road[:,0]<=cfg.ground_anchor_x_max)&(abs(road[:,1])<=cfg.ground_anchor_half_width)]
    wrong=_ransac_ground(near,cfg)
    assert wrong is not None and abs(-wrong[3]/wrong[2]-cfg.ground_z)>cfg.ground_distance
    plane=fit_ground(road,cfg)
    assert abs(-plane[3]/plane[2]-cfg.ground_z)<.02
    result=detect(road,cfg)
    assert result.valid and any(o['size'][2]<.1 for o in result.objects)


def test_insufficient_near_support_and_expected_height_shift_preserve_legacy_fallback():
    for road in (grid(xmin=15.),grid(z=-.65)):
        cfg=recorded_config();expected=_ransac_ground(road,cfg);actual=fit_ground(road,cfg)
        assert expected is not None and np.array_equal(actual,expected)


def test_anchor_requires_full_scene_support_and_can_be_disabled():
    small=grid(xmin=4.,xmax=10.,ymin=-3.,ymax=3.,nx=12,ny=10)
    ditch=grid(xmin=15.,xmax=35.,ymin=-12.,ymax=12.,z=-.8,nx=120,ny=80)
    points=np.vstack([small,ditch]);cfg=recorded_config()
    assert abs(fit_ground(points,cfg)[3]-.8)<.02
    disabled=replace(cfg,ground_anchor_enabled=False)
    assert np.array_equal(fit_ground(points,disabled),_ransac_ground(points,disabled))


@pytest.mark.parametrize('count',[2,3,4,5])
def test_far_vertical_column_does_not_disappear_when_one_observation_is_added(count):
    points=np.column_stack([np.linspace(30.,30.05,count),np.zeros(count),np.linspace(.3,1.3,count)])
    result=clusters(points,Config(adaptive_clustering=True),np.array([0.,0.,1.,0.]))
    assert len(result)==1 and result[0]['point_count']==count


def test_vertical_pair_feature_does_not_accept_flat_noise_wide_pairs_or_near_pairs():
    cfg=Config(adaptive_clustering=True);plane=np.array([0.,0.,1.,0.])
    for points in ([[30.,0.,1.],[30.05,0.,1.]],[[30.,0.,.16],[30.05,0.,.2]],
                   [[30.,0.,.2],[30.4,0.,1.2]],[[10.,0.,.3],[10.05,0.,1.3]]):
        assert not clusters(np.asarray(points),cfg,plane)
    vertical=np.array([[30.,0.,.3],[30.05,0.,1.3]])
    assert not clusters(vertical,replace(cfg,retain_vertical_pairs=False),plane)


@pytest.mark.parametrize('kwargs',[dict(ground_anchor_x_max=3.),dict(ground_anchor_half_width=0.)])
def test_invalid_anchor_region_is_rejected(kwargs):
    with pytest.raises(ValueError):Config(**kwargs).validate()


def test_disabled_anchor_does_not_restrict_legacy_vehicle_front_dimensions():
    Config(ground_anchor_enabled=False,body_x_max=12.).validate()


def test_raised_platform_cannot_certify_itself_across_roi_on_height_shifted_road():
    x,y=np.meshgrid(np.linspace(12.5,35.,60),np.linspace(-8.,8.,40))
    road=np.column_stack([x.ravel(),y.ravel(),np.full(x.size,-.65)])
    x,y=np.meshgrid(np.linspace(4.,12.,80),np.linspace(-1.6,1.6,40))
    platform=np.column_stack([x.ravel(),y.ravel(),-.5+.045*x.ravel()])
    points=np.vstack([road,platform]);cfg=Config(ground_z=-.5)
    before=detect(points,replace(cfg,ground_anchor_enabled=False));after=detect(points,cfg)
    assert before.valid and after.valid and len(before.obstacle_points)>1000
    assert np.array_equal(before.plane,after.plane)
    assert len(after.obstacle_points)==len(before.obstacle_points)
    assert len(after.objects)==len(before.objects)>0


def test_height_shifted_uniform_sloped_road_keeps_legacy_model_and_stays_clear():
    points=grid(z=-.65,slope=.03);cfg=recorded_config()
    expected=_ransac_ground(points,cfg);actual=fit_ground(points,cfg)
    assert np.array_equal(actual,expected)
    assert np.max(abs(plane_distance(points,actual)))<1e-6
    result=detect(points,cfg)
    assert result.valid and not result.objects
