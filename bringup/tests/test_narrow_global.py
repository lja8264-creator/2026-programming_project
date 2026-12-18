"""Recorded narrow passage: shrink only static padding, never the car body."""
import json,copy,math,time
from pathlib import Path
from dataclasses import fields
import numpy as np
import pytest,yaml
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_road import LatticeRoad
from morai_navigation.lattice_core import projection
from morai_navigation.narrow_global import feedback_curvature
from test_local_path_executor import executor
from test_candidate_handoff import fresh

ROOT=Path(__file__).parents[1]


def scene(name='narrow_global_stop.json'):
    d=json.loads((ROOT/'tests/fixtures'/name).read_text())
    params=yaml.safe_load((ROOT/'src/morai_bringup/config/lattice_follow.yaml').read_text())['lattice_inspector']['ros__parameters']
    cfg=InspectionConfig(**{f.name:params[f.name]for f in fields(InspectionConfig)if f.name in params})
    cfg.cruise_mps=60/3.6;cfg.minimum_horizon_m=50.;cfg.maximum_horizon_m=100.;cfg.horizon_time_s=8.
    road=LatticeRoad(json.loads((ROOT/'src/morai_navigation/maps/katri/link_set.json').read_text()),d['link_ids'],cache_static_geometry=True)
    core=LocalRouteSelector(np.array(d['reference']),road,cfg,fixed_cruise_speed=True)
    core.narrow_initial_curvature=d['initial_curvature'];pose=np.array(d['pose']);objects=d['objects']
    for ob in objects:
        for key in ('center','size','polygon','velocity'):
            if key in ob:ob[key]=np.array(ob[key])
    return core,pose,objects


@pytest.mark.parametrize('initial',[None,.0354678])
def test_recorded_global_line_can_crawl_with_reduced_margin_and_checked_entry(initial):
    core,pose,objects=scene();station=projection(core.reference,pose)[0];path=core.global_window(station,50.);before=path['xy'].copy()
    if initial is not None:core.narrow_initial_curvature=initial
    core.cfg.narrow_global_enabled=False
    assert core.validate(path,pose,objects)==(False,'CURRENT_BODY_OCCUPIED')
    core.cfg.narrow_global_enabled=True
    assert core.validate(path,pose,objects)==(True,'VALIDATED')
    assert path['narrow_global']['margin_m']==.05
    out=core.update(inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH'),pose,objects,0.,0)
    assert out['state']=='FOLLOW_GLOBAL' and 0<out['speed_mps']<=core.cfg.narrow_global_speed_mps
    np.testing.assert_array_equal(path['xy'],before)


@pytest.mark.parametrize('fault',['physical_block','return','fast','heading','missing_feedback','large_steer','moving_actor','off_reference'])
def test_narrow_policy_does_not_authorize_other_failures(fault):
    core,pose,objects=scene();path=core.global_window(projection(core.reference,pose)[0],50.)
    if fault=='physical_block':objects.append(dict(id=99,center=np.r_[pose[:2],1.],size=np.array([2.,2.,2.]),yaw=0.))
    if fault=='return':path['return_path']=True
    if fault=='fast':pose[3]=10.
    if fault=='heading':pose[2]+=.15
    if fault=='missing_feedback':core.narrow_initial_curvature=None
    if fault=='large_steer':core.narrow_initial_curvature=core.cfg.route_curvature_limit+.01
    if fault=='moving_actor':objects[0]['velocity']=np.array([.2,0.])
    if fault=='off_reference':path['xy'][:,0]+=.03
    assert not core.validate(path,pose,objects)[0]
    assert not path.get('narrow_global')


def test_new_obstacle_is_rechecked_and_normal_clearance_restores_cruise():
    core,pose,objects=scene();path=core.global_window(projection(core.reference,pose)[0],50.)
    assert core.validate(path,pose,objects)[0]and path.get('narrow_global')
    assert core.validate(path,pose,[])[0]and not path.get('narrow_global')
    out=core.update(inspect_candidates(pose,[],core.cfg,core.reference,reference_source='GLOBAL_PATH'),pose,[],0.,0)
    assert out['speed_mps']>core.cfg.narrow_global_speed_mps


def test_executor_rechecks_and_caps_a_high_speed_proposal(executor,monkeypatch):
    from geometry_msgs.msg import Point,PoseStamped
    from vehicle_state_interface_msgs.msg import TrackedObstacle
    n=executor;n.cfg.narrow_global_enabled=True;n.cfg.narrow_global_speed_mps=2.5;n.state.pose.position.y=.1
    import morai_navigation.narrow_global as policy
    monkeypatch.setattr(policy,'_entry_rejection',lambda *a: 'ENTRY_ROLLOUT_COLLISION' if a[-2]>1.0 else None)
    ob=TrackedObstacle();ob.id=5;ob.pose.position=Point(x=3.,y=1.77,z=1.);ob.pose.orientation.w=1.;ob.size.x=2.;ob.size.y=1.;ob.size.z=2.
    ob.occupied_footprint=[Point(x=x,y=y)for x,y in [(2.,1.27),(4.,1.27),(4.,2.27),(2.,2.27)]]
    n.objects.objects.append(ob);fresh(n);now=n.get_clock().now().nanoseconds/1e9
    n.guard_feedback=dict(input_valid=True,map_id=1,sent_map_id=1,stamp_s=now,state_stamp_s=now,sent_stamp_s=now,sent_curvature=0.)
    n.guard_feedback_rx=time.monotonic();n.tick()
    assert n.output.msg.valid and n.output.msg.target_speed_mps<=1.
    assert json.loads(n.status_pub.msg.data)['narrow_global']['margin_m']==.05
    n.objects.objects[0].pose.position.y=0.
    for p in n.objects.objects[0].occupied_footprint:p.y-=1.77
    fresh(n);n.tick();assert n.output.msg.blocked


def test_feedback_requires_fresh_state_and_matching_map():
    f=dict(input_valid=True,map_id=1,sent_map_id=1,stamp_s=10.,state_stamp_s=10.,sent_stamp_s=1.,sent_curvature=.002)
    assert feedback_curvature(f,10.,1,.1)==.002
    assert feedback_curvature(f,11.,1,.1)is None
    assert feedback_curvature(f,10.,2,.1)is None


def test_feedback_is_received_while_execution_callback_is_busy(executor):
    import threading,rclpy
    from rclpy.executors import MultiThreadedExecutor
    from std_msgs.msg import String
    n=executor;peer=rclpy.create_node('isolated_narrow_feedback_source');pub=peer.create_publisher(String,'/safety/status',1)
    pool=MultiThreadedExecutor(num_threads=2);pool.add_node(n);thread=threading.Thread(target=pool.spin,daemon=True)
    entered=threading.Event();release=threading.Event();thread.start();timer=None
    try:
        deadline=time.monotonic()+2.
        while not pub.get_subscription_count()and time.monotonic()<deadline:time.sleep(.01)
        assert pub.get_subscription_count()
        def busy():
            timer.cancel();entered.set();release.wait(1.)
        timer=n.create_timer(.01,busy)
        assert entered.wait(1.)
        pub.publish(String(data=json.dumps(dict(input_valid=True,narrow_feedback_test=123))))
        deadline=time.monotonic()+.4
        while (n.guard_feedback or {}).get('narrow_feedback_test')!=123 and time.monotonic()<deadline:time.sleep(.005)
        assert (n.guard_feedback or {}).get('narrow_feedback_test')==123
        assert not release.is_set()
    finally:
        release.set();pool.shutdown(timeout_sec=2.);thread.join(timeout=2.);peer.destroy_node()


def test_recorded_midpass_uses_small_checked_entry_instead_of_snapping_to_line():
    core,pose,objects=scene('narrow_global_entry.json')
    station=projection(core.reference,pose)[0];raw=core.global_window(station,50.)
    assert not core.validate(raw,pose,objects)[0]
    out=core.update(inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH'),pose,objects,0.,0)
    assert out['path']is not None and out['state']=='FOLLOW_GLOBAL' and out['speed_mps']<=core.cfg.narrow_global_speed_mps
    assert out['path']['source_geometry']=='NARROW_GLOBAL_ENTRY'
    assert np.linalg.norm(out['path']['xy'][0]-pose[:2])<.01
    assert core.validate(out['path'],pose,objects)[0]


def test_distant_obstruction_keeps_checked_low_speed_prefix_instead_of_stopping_now():
    core,pose,objects=scene('narrow_global_distant_block.json')
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    out=core.update(result,pose,objects,0.,0)
    assert out['path']is not None and out['state']=='FOLLOW_GLOBAL' and 0<out['speed_mps']<=core.cfg.narrow_global_speed_mps
    assert out['path']['braking_prefix']and not out['terminal']
    evidence=result['narrow_global_prefix'];assert evidence['accepted']
    assert evidence['prefix_length_m']<evidence['first_collision_station_m']
    assert core.validate(out['path'],pose,objects)[0]


def test_distant_prefix_policy_does_not_intervene_at_cruising_speed():
    core,pose,objects=scene('narrow_global_distant_block.json');pose[3]=10.
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    core.update(result,pose,objects,0.,0)
    assert not result.get('narrow_global_prefix',{}).get('accepted')


@pytest.mark.parametrize('speed',[1.25,2.])
def test_safe_moving_pass_does_not_hit_the_old_1p2_mps_gate(speed):
    core,pose,objects=scene();pose[3]=speed
    path=core.global_window(projection(core.reference,pose)[0],50.)
    assert core.validate(path,pose,objects)[0]
    assert path['narrow_global']['speed_limit_mps']>1.


def test_lower_validated_speed_is_selected_instead_of_discarding_path(monkeypatch):
    import morai_navigation.narrow_global as policy
    core,pose,objects=scene()
    monkeypatch.setattr(policy,'_entry_rejection',lambda *a:'ENTRY_ROLLOUT_COLLISION'if a[-2]>1.5 else None)
    result=inspect_candidates(pose,objects,core.cfg,core.reference,reference_source='GLOBAL_PATH')
    out=core.update(result,pose,objects,0.,0)
    assert out['path']is not None and out['speed_mps']==1.5
    audit=out['path']['narrow_global'];assert audit['speed_limit_mps']==1.5
    assert audit['speed_trials'][0]['reason']=='ENTRY_ROLLOUT_COLLISION'
    assert audit['speed_trials'][-1]['reason']=='VALIDATED'


def narrow_synthetic(reference,obstacle,initial_curvature=0.):
    cfg=InspectionConfig(narrow_global_enabled=True,narrow_global_speed_mps=2.5,
        global_entry_distance_m=1.,global_entry_heading_rad=.4)
    xyz=np.c_[reference,np.zeros(len(reference))]
    road=LatticeRoad([dict(idx='a',points=xyz.tolist(),width_start=3.5,width_end=3.5)],['a'])
    core=LocalRouteSelector(reference,road,cfg,fixed_cruise_speed=True)
    core.narrow_initial_curvature=initial_curvature
    return core,[obstacle]


def test_checked_gentle_global_bend_is_not_rejected_by_old_straight_only_gate():
    theta=np.arange(0.,.8,.005);reference=np.c_[50*np.sin(theta),50*(1-np.cos(theta))]
    ob=dict(id=1,center=np.array([.4,1.3,1.]),size=np.array([.5,.2,2.]),yaw=0.,
        polygon=np.array([[.15,1.2],[.65,1.2],[.65,1.4],[.15,1.4]]))
    core,objects=narrow_synthetic(reference,ob,.02);pose=np.zeros(4);path=core.global_window(0.,30.)
    assert np.max(abs(np.diff(path['yaw'])/np.linalg.norm(np.diff(path['xy'],axis=0),axis=1)))>.01
    assert core.validate(path,pose,objects)[0]
    assert path['narrow_global']['margin_m']==.05


def test_small_heading_corrections_do_not_toggle_the_old_seven_hundredths_gate():
    reference=np.c_[np.arange(0.,50.,.25),np.zeros(200)]
    ob=dict(id=1,center=np.array([-.8,1.31,1.]),size=np.array([.3,.2,2.]),yaw=0.,
        polygon=np.array([[-.95,1.21],[-.65,1.21],[-.65,1.41],[-.95,1.41]]))
    core,objects=narrow_synthetic(reference,ob)
    for heading in (.069,.071,.12,.09):
        path=core.global_window(0.,30.);pose=np.array([0.,0.,heading,0.])
        assert core.validate(path,pose,objects)[0],(heading,path.get('narrow_global_check'))
        assert path['narrow_global']['speed_limit_mps']>0.
