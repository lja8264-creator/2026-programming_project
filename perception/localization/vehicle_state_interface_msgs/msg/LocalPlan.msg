# Low-speed local lattice result in header.frame_id. Invalid/blocked means stop.
std_msgs/Header header
std_msgs/Header route_header
builtin_interfaces/Time obstacle_stamp
int32 map_id -1
geometry_msgs/PoseStamped[] poses
bool valid false
bool blocked true
bool terminal false
float64 target_speed_mps 0.0
string status
