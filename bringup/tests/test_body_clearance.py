import math
import numpy as np
import pytest
from morai_common.body_clearance import observed_body_clearance
from morai_common.safety import VehicleEnvelope


def item(x,y):
    return dict(polygon=np.array([[x-1,y-.5],[x+1,y-.5],[x+1,y+.5],[x-1,y+.5]]))


def test_body_gap_is_not_center_distance_and_includes_uncertainty():
    envelope=VehicleEnvelope();obj=item(7.,0.)
    assert observed_body_clearance([0.,0.,0.],[obj],envelope)==pytest.approx(2.5)
    obj['extra_padding']=.6
    assert observed_body_clearance([0.,0.,0.],[obj],envelope)==pytest.approx(1.9)
    assert math.isinf(observed_body_clearance([0.,0.,0.],[],envelope))
    assert observed_body_clearance([7.,0.,0.],[obj],envelope)==0


def test_rotated_body_gap():
    assert observed_body_clearance([0.,0.,math.pi/2],[item(0.,6.)],VehicleEnvelope())==pytest.approx(2.)
