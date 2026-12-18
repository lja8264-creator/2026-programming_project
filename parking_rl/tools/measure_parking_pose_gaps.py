"""Read-only measurement of actual pose spacing and raw/canonical validity."""
import argparse,json,time
from collections import Counter
from pathlib import Path
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from vehicle_state_interface_msgs.msg import LidarObstacles,TrackedObstacles
from rclpy.qos import QoSProfile,ReliabilityPolicy

p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seconds',type=float,default=20.);p.add_argument('--output',required=True)
a=p.parse_args();rclpy.init();node=rclpy.create_node('parking_pose_gap_observer')
stamps=[];ages=[];raw=Counter();canonical=Counter();last=[None];rx_gaps=[];last_rx=[None]
def pose(m):
 t=m.header.stamp.sec+m.header.stamp.nanosec/1e9;now=node.get_clock().now().nanoseconds/1e9
 if last[0] is not None and t>last[0]:stamps.append(t-last[0])
 last[0]=t;ages.append(now-t)
 received=time.monotonic()
 if last_rx[0] is not None:rx_gaps.append(received-last_rx[0])
 last_rx[0]=received
node.create_subscription(Odometry,'/localization/kinematic_state',pose,256)
q=QoSProfile(depth=10,reliability=ReliabilityPolicy.BEST_EFFORT)
node.create_subscription(LidarObstacles,'/perception/lidar_obstacles',lambda m:raw.update([('OK' if m.valid else m.status)]),q)
node.create_subscription(TrackedObstacles,'/safety/current_obstacles',lambda m:canonical.update([('OK' if m.valid else m.status)]),q)
end=time.monotonic()+a.seconds
while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.05)
def stats(values):return dict(count=len(values),maximum=max(values),p95=float(np.percentile(values,95))) if values else {}
result=dict(read_only=True,observation_seconds=a.seconds,pose_source_gap_s=stats(stamps),pose_source_gaps_over_250ms=sum(x>.25 for x in stamps),pose_receipt_gap_s=stats(rx_gaps),pose_age_s=stats(ages),raw_status=dict(raw),canonical_status=dict(canonical))
Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
node.destroy_node();rclpy.shutdown()
