# header.stamp remains the input scan time, including stale/error reports.
std_msgs/Header header
# Only valid=true with status=OK denotes a successfully processed observation.
# Empty objects with valid=false never means that the road is clear.
bool valid false
string status
uint32 input_point_count
uint32 filtered_point_count
LidarObstacle[] objects
