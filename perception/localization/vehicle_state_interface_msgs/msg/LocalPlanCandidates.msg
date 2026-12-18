# One atomic proposal: selected path followed by up to two alternatives.
# Every plan carries original route/sensor stamps and needs execution recheck.
std_msgs/Header header
# First index of the preferred pair: 2 (far), 1 (middle), 0 (near), -1 (inactive).
int32 preferred_band -1
int32[] indices
vehicle_state_interface_msgs/LocalPlan[] plans
