# Oriented geometric obstacle candidate in the parent message frame.
# id is local to this scan, NOT a tracked object ID.
uint32 id
geometry_msgs/Point center
geometry_msgs/Vector3 size
# Box axes, not object travel direction or semantic heading.
geometry_msgs/Quaternion orientation
# Actual measured support points (hull vertices plus sparse wall samples), in the parent frame.
# Allows map visualization to refit a gravity-aligned box after a full 3D transform.
geometry_msgs/Point[] support_points
# XY distance to the nearest observed cluster point from vehicle-frame origin.
# This is not bumper clearance, stopping distance, or collision risk.
float64 distance_m
uint32 point_count

# Geometric low, flat, extended surface candidate; not semantic sidewalk classification.
# Consumers must retain on-road obstacles and must not use this flag alone for control.
bool low_surface_candidate false
