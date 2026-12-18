# MORAI vehicle state. Measurements only; this message does not command a vehicle.
# Pose frame: header.frame_id. Twist frame: child_frame_id.
# header.stamp is ROS receipt time for the current UDP-based publisher.
std_msgs/Header header
string child_frame_id

# Position in metres and orientation as a quaternion (x, y, z, w).
geometry_msgs/Pose pose

# Linear velocity: m/s. Angular velocity: rad/s.
# Current MORAI parser measures forward speed only (twist.linear.x).
# Unmeasured components must not be interpreted as measured zeros.
geometry_msgs/Twist twist

# Simulator map identifier; -1 means no map identifier is available.
int32 map_id -1

# State validity. Only VALID indicates a fresh, usable vehicle state.
uint8 WAITING_FOR_DATA=0
uint8 VALID=1
uint8 STALE=2
uint8 INVALID=3
uint8 MAP_CHANGED=4
uint8 status 0
string status_message

# Received MORAI status layout, used only by the UDP command bridge.
uint16 status_packet_length 0
