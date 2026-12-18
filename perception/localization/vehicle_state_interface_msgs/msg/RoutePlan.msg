# Directed MGeo route in a single map frame; empty poses clear the route.
std_msgs/Header header
int32 map_id -1
geometry_msgs/PoseStamped[] poses
string[] link_ids
