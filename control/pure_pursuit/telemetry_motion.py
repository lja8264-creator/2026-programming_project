"""ROS-free detection of discontinuities between actual telemetry samples."""
import math


def telemetry_repositioned(previous,current,configured_speed_mps):
    if previous is None or previous.status!=previous.VALID or current.status!=current.VALID:return False
    if previous.map_id!=current.map_id or previous.header.frame_id!=current.header.frame_id:return False
    def stamp(msg):return msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
    dt=stamp(current)-stamp(previous)
    if dt<=0:return False
    values=(previous.pose.position.x,previous.pose.position.y,current.pose.position.x,current.pose.position.y,
            previous.twist.linear.x,current.twist.linear.x,configured_speed_mps)
    if not all(math.isfinite(v) for v in values):return False
    bound=max(abs(previous.twist.linear.x),abs(current.twist.linear.x),configured_speed_mps)*dt+1.
    return math.hypot(current.pose.position.x-previous.pose.position.x,current.pose.position.y-previous.pose.position.y)>max(2.,bound)
