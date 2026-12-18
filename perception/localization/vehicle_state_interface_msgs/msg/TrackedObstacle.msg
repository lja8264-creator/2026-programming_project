# Canonical map-frame obstacle used by visualization, planning and safety.
uint32 id
uint32 source_id
geometry_msgs/Pose pose
geometry_msgs/Vector3 size
geometry_msgs/Vector3 velocity
# Measured points remain distinct from the conservative occupied polygon.
geometry_msgs/Point[] observed_points
geometry_msgs/Point[] occupied_footprint
builtin_interfaces/Time last_observed_stamp
float64 uncertainty_m
float64 velocity_uncertainty_mps
float64 turn_rate_rps
bool motion_verified false
bool partial_observation false
bool structure false
bool surface_only false
bool coasting false
