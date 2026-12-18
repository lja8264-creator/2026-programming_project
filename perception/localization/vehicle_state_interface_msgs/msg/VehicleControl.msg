# Controller output. SI units; positive steering angle turns left.
std_msgs/Header header
int32 map_id -1
float64 target_speed_mps
float64 steering_tire_angle
bool stop true
# True after explicit manual start or enabled fresh-goal auto start succeeds.
bool active false
