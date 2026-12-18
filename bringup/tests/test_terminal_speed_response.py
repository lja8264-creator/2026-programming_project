import numpy as np
import pytest
from morai_navigation.speed_profile import terminal_speed_limit


def test_response_stops_at_real_goal_without_early_zero():
    x=np.arange(0.,20.01,.25);xy=np.c_[x,np.zeros(len(x))]
    for remaining in [.1,.65,2.,5.,15.]:
        limit=terminal_speed_limit(xy,[20-remaining,0.,0.,4.],50/3.6)
        assert limit>0 and limit*.5+limit*limit/2<=remaining+1e-9
    assert terminal_speed_limit(xy,[20.,0.,0.,0.],50/3.6)==0
    with pytest.raises(ValueError):terminal_speed_limit(xy,[0,0,0,0],5.,response_s=0.)
