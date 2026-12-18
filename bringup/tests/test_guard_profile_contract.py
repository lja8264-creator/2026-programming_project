"""Unavailable preview conversion must not acknowledge a clear envelope."""
import copy
import numpy as np
from morai_navigation.lattice_route_planner import guard_profile_payload


def sample():
    xy=np.column_stack([np.arange(0.,20.25,.25),np.zeros(81)])
    preview=dict(horizon_m=15.,deceleration_delay_reserve_m=3.5,
        samples=[dict(station_m=6.,guard_limit_mps=1.)],controller_rollout_samples=[])
    return (xy,np.array([0.,0.,0.,3.])),preview


def test_no_finite_limits_is_clear_but_missing_preview_is_not():
    geometry,preview=sample();preview['samples'][0]['guard_limit_mps']=None
    assert guard_profile_payload(geometry,preview,1.)=={'no_constraints':True}
    assert guard_profile_payload(geometry,None,1.)=={'unavailable':True}


def test_finite_constraint_with_failed_rollout_projection_is_unavailable():
    geometry,preview=sample()
    preview['controller_rollout_samples']=[dict(station_m=3.,guard_limit_mps=.8,pose=[3.,2.,0.,3.])]
    result=guard_profile_payload(geometry,preview,1.)
    assert result=={'unavailable':True} and not result.get('no_constraints')


def test_successful_profile_keeps_finite_and_zero_limits_and_planning_deceleration():
    geometry,preview=sample();preview['samples'][0]['guard_limit_mps']=0.
    result=guard_profile_payload(geometry,preview,1.)
    assert result['no_constraints'] is False and result['constraints']==[[6.,0.]]
    assert result['deceleration_mps2']==1.
