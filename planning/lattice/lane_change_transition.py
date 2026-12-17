"""Speed-preserving quintic transition length; map-frame SI, no ROS."""
import math


def transition_length(speed_mps, lateral_delta_m, minimum_m=16.,
                      lateral_acceleration_mps2=1.5, lateral_jerk_mps3=2., minimum_time_s=3.):
    values=(speed_mps,lateral_delta_m,minimum_m,lateral_acceleration_mps2,
            lateral_jerk_mps3,minimum_time_s)
    if not all(math.isfinite(v) for v in values) or any(v<=0 for v in values[2:]):
        raise ValueError('Invalid lane-change transition policy')
    delta=abs(lateral_delta_m)
    if delta<1e-6:return minimum_m
    # For 10u³-15u⁴+6u⁵, max |d²/du²|=10/sqrt(3),
    # max |d³/du³|=60. These size a straight-reference maneuver;
    # full curved-road geometry, body sweep and tracking caps still apply.
    duration=max(minimum_time_s,math.sqrt((10/math.sqrt(3))*delta/lateral_acceleration_mps2),
                 (60*delta/lateral_jerk_mps3)**(1/3))
    return max(minimum_m,abs(speed_mps)*duration)
