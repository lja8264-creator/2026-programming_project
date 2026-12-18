"""A moving braking envelope lowers speed without authorizing a blocked path."""
import copy,hashlib,json,time
import numpy as np
import pytest
from std_msgs.msg import String
from morai_navigation.moving_guard_profile import build_guard_profile
from test_local_path_executor import executor


def hint(n,source=None,geometry=None,clear=False):
    source=source or n.candidate
    xy=np.asarray(geometry if geometry is not None else n.geometry[0],float)
    profile={} if clear else build_guard_profile(xy,[0.,0.,0.,3.],dict(
        horizon_m=35.,deceleration_delay_reserve_m=3.5,
        samples=[dict(station_m=5.,guard_limit_mps=1.)]),2.)
    assert profile is not None
    profile.update(candidate_stamp_ns=source.header.stamp.sec*10**9+source.header.stamp.nanosec,
        route_stamp_ns=source.route_header.stamp.sec*10**9+source.route_header.stamp.nanosec,
        map_id=source.map_id,frame_id=source.header.frame_id,route_frame_id=source.route_header.frame_id,
        geometry_digest=hashlib.sha256(np.asarray(xy,dtype='<f8').tobytes()).hexdigest(),no_constraints=clear)
    return profile


def observe(n,x):
    s=copy.deepcopy(n.state);s.pose.position.x=x;s.header.stamp=n.get_clock().now().to_msg();n.on_state(s)
    o=copy.deepcopy(n.objects);o.header.stamp=n.get_clock().now().to_msg();n.on_objects(o)


def test_current_progress_updates_a_scalar_that_has_not_been_replanned(executor):
    n=executor;n.moving_guard_profile_enabled=True;original=n.candidate.header.stamp
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=hint(n)))))
    n.tick();first=n.output.msg.target_speed_mps;assert 0<first<3.
    observe(n,1.);n.tick();second=n.output.msg.target_speed_mps
    assert n.output.msg.valid and 0<second<first
    assert n.candidate.header.stamp==original and n.candidate.target_speed_mps==3.
    assert json.loads(n.status_pub.msg.data)['moving_guard_profile']['advanced_m']==pytest.approx(1.)


def test_expiry_cannot_raise_an_already_applied_same_generation_cap(executor):
    n=executor;n.moving_guard_profile_enabled=True
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=hint(n)))))
    now=n.get_clock().now().nanoseconds/1e9
    initial=n.moving_speed_limit(n.candidate,n.geometry,np.array([1.,0.,0.,3.]),now)['speed_limit_mps']
    expired=n.moving_speed_limit(n.candidate,n.geometry,np.array([2.,0.,0.,3.]),now+1.)
    assert expired['speed_limit_mps']<=initial and expired['retained_minimum']


@pytest.mark.parametrize('order',['profile_first','candidate_first'])
def test_cross_topic_order_never_temporarily_relaxes_last_emitted_restriction(executor,order):
    n=executor;n.moving_guard_profile_enabled=True
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=hint(n)))))
    n.tick();previous=n.output.msg.target_speed_mps;assert previous<3.
    source=copy.deepcopy(n.candidate);source.header.stamp=n.get_clock().now().to_msg()
    profile=hint(n,source=source,clear=True)
    if order=='profile_first':n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=profile))))
    n.on_candidate(source);n.tick()
    if order=='candidate_first':
        assert n.output.msg.valid and n.output.msg.target_speed_mps<=previous
        n.tick();assert n.output.msg.target_speed_mps<=previous
        n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=profile))))
        n.tick()
    assert n.output.msg.valid and n.output.msg.target_speed_mps==3.


@pytest.mark.parametrize('field',['map_id','frame_id','route_frame_id','route_stamp_ns','geometry_digest','xy'])
def test_mismatched_profile_is_not_a_path_failure_or_new_authority(executor,field):
    n=executor;n.moving_guard_profile_enabled=True;p=hint(n)
    if field=='xy':p[field]=(np.asarray(p[field])+[10.,0.]).tolist()
    elif field in ('map_id','route_stamp_ns'):p[field]+=1
    else:p[field]='wrong'
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=p))))
    n.tick();assert n.output.msg.valid and n.output.msg.target_speed_mps==3.


def test_profile_identity_does_not_apply_another_generation_restriction(executor):
    n=executor;n.moving_guard_profile_enabled=True;p=hint(n);p['candidate_stamp_ns']+=1
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=p))))
    n.tick();assert n.output.msg.valid and n.output.msg.target_speed_mps==3.


def test_route_change_clears_all_old_hint_and_minimum_state(executor):
    n=executor;n.moving_guard_profile_enabled=True
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=hint(n)))))
    n.tick();assert n.guard_profile_caps and n.last_moving_output is not None
    n.on_route(copy.deepcopy(n.route))
    assert not n.guard_profiles and not n.guard_profile_caps and n.last_moving_output is None


def test_new_safe_hint_never_overrides_fresh_body_collision(executor):
    from test_validated_geometry_hold import obstruction
    n=executor;n.moving_guard_profile_enabled=True
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=hint(n,clear=True)))))
    obstruction(n);n.tick()
    assert n.output.msg.blocked and not n.output.msg.valid and 'FULL_BODY_COLLISION' in n.output.msg.status


def test_zero_future_guard_limit_stops_explicitly_without_publishing_valid_zero(executor):
    n=executor;n.moving_guard_profile_enabled=True;p=hint(n)
    p['constraints']=[[1.,0.]]
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=p))))
    n.tick();assert n.output.msg.blocked and not n.output.msg.valid
    assert 'GUARD_PROFILE_NO_BRAKING_SPACE' in n.output.msg.status


def test_missing_then_late_expired_profile_does_not_release_pending_ceiling(executor):
    n=executor;n.moving_guard_profile_enabled=True
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=hint(n)))))
    n.tick();previous=n.output.msg.target_speed_mps
    source=copy.deepcopy(n.candidate);source.header.stamp=n.get_clock().now().to_msg();n.on_candidate(source)
    now=n.get_clock().now().nanoseconds/1e9;pose=np.array([0.,0.,0.,0.])
    assert n.moving_speed_limit(source,n.geometry,pose,now+1.)['speed_limit_mps']<=previous
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=hint(n,clear=True)))))
    assert n.moving_speed_limit(source,n.geometry,pose,now+1.)['speed_limit_mps']<=previous


def test_unavailable_profile_is_not_clear_acknowledgement(executor):
    n=executor;n.moving_guard_profile_enabled=True
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=hint(n)))))
    n.tick();previous=n.output.msg.target_speed_mps
    source=copy.deepcopy(n.candidate);source.header.stamp=n.get_clock().now().to_msg();n.on_candidate(source)
    p=hint(n,clear=True);p['unavailable']=True
    n.on_speed_profile(String(data=json.dumps(dict(guard_speed_profile=p))))
    n.tick();assert n.output.msg.target_speed_mps<=previous
