"""A global return keeps the same mechanical check it passed at the planner."""
import math
import numpy as np
import pytest
from morai_navigation.plan_contract import path_status,global_reference,GLOBAL_RETURN_STATUS
from morai_navigation.lattice_inspection import InspectionConfig
from morai_navigation.local_route_core import LocalRouteSelector


def test_global_curve_return_preserves_its_physical_limit_without_widening_local_returns():
    angles=np.linspace(0.,.6,41);xy=5*np.column_stack([np.cos(angles),np.sin(angles)])
    yaw=angles+math.pi/2;pose=np.r_[xy[0],yaw[0],0.]
    class Road:
        def contains(self,*args):return True
    validator=LocalRouteSelector(xy,Road(),InspectionConfig())
    curve=dict(xy=xy,yaw=yaw,global_follow=True)
    assert validator.validate(curve,pose,[])==(True,'VALIDATED')
    encoded=path_status('RETURN_GLOBAL',curve)
    assert encoded==GLOBAL_RETURN_STATUS
    transported=dict(curve,global_follow=global_reference(encoded))
    assert validator.validate(transported,pose,[])==(True,'VALIDATED')
    local_return=dict(curve,global_follow=False)
    assert path_status('RETURN_GLOBAL',local_return)=='RETURN_GLOBAL'
    assert not global_reference('RETURN_GLOBAL')
    assert validator.validate(local_return,pose,[])==(False,'STEERING_LIMIT')


@pytest.mark.parametrize('status',['FOLLOW_LOCAL','RETURN_GLOBAL','RETURN_GLOBAL_UNKNOWN',
    'BLOCKED: '+GLOBAL_RETURN_STATUS,'FOLLOW_GLOBAL_UNKNOWN','',GLOBAL_RETURN_STATUS+' '])
def test_unknown_or_local_status_never_acquires_global_curvature_policy(status):
    assert not global_reference(status)


@pytest.mark.parametrize('state',['FOLLOW_GLOBAL','FOLLOW_LOCAL','RETURN_GLOBAL'])
def test_checked_braking_prefix_survives_transport_without_widening_unknown_status(state):
    from morai_navigation.plan_contract import braking_prefix
    path=dict(braking_prefix=True,global_follow=state!='FOLLOW_LOCAL')
    status=path_status(state,path)
    assert braking_prefix(status)
    assert global_reference(status)==(state!='FOLLOW_LOCAL')
    assert path_status(status,path)==status
    assert not braking_prefix('FOLLOW_GLOBAL_UNKNOWN:BRAKING_PREFIX')
    assert not global_reference('FOLLOW_GLOBAL_UNKNOWN:BRAKING_PREFIX')
