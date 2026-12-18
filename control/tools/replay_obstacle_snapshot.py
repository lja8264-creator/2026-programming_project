#!/usr/bin/env python3
"""Offline check of saved state.cdr/raw.cdr through canonical occupancy.

Does not initialize a ROS graph, publish messages, or send UDP commands.
Input pose must correspond to the scan time (the incident snapshot was stopped).
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from geometry_msgs.msg import TransformStamped
from rclpy.serialization import deserialize_message
from vehicle_state_interface_msgs.msg import CmdAndPoseVel,LidarObstacles
from morai_common.collision import collides
from morai_common.occupancy import decode_occupancy,stamp_seconds
from morai_common.safety import VehicleEnvelope,braking_envelope
from morai_lidar_perception.map_obstacle_view import MapObstacleView
from morai_lidar_perception.obstacle_tracking import ObstacleTracker


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    state=deserialize_message((args.snapshot/'state.cdr').read_bytes(),CmdAndPoseVel)
    raw=deserialize_message((args.snapshot/'raw.cdr').read_bytes(),LidarObstacles)
    if not raw.valid or state.status!=CmdAndPoseVel.VALID:raise ValueError('Recorded inputs invalid')
    tf=TransformStamped();tf.header=raw.header
    tf.transform.translation.x=state.pose.position.x;tf.transform.translation.y=state.pose.position.y;tf.transform.translation.z=state.pose.position.z
    tf.transform.rotation=state.pose.orientation
    view=MapObstacleView.__new__(MapObstacleView)
    view.frame=state.header.frame_id;view.map_id=state.map_id;view.suppress_low=True
    view.road_mask=None;view.surface_ceiling=.1;messages=[]
    view.canonical_pub=SimpleNamespace(publish=messages.append)
    detections=view.measurements(raw,tf,retain_all=True);when=stamp_seconds(raw.header.stamp)
    tracker=ObstacleTracker();tracker.update(detections,when)
    view.publish_canonical([tracker.display_item(t,when) for t in tracker.tracks.values()],raw.header.stamp)
    objects,_=decode_occupancy(messages[-1],when,state.header.frame_id,state.map_id)
    q=state.pose.orientation;p=state.pose.position
    yaw=math.atan2(2*(q.w*q.z+q.x*q.y),q.w*q.w+q.x*q.x-q.y*q.y-q.z*q.z)
    pose=np.array([p.x,p.y,yaw,state.twist.linear.x])
    config=yaml.safe_load((Path(__file__).resolve().parents[1]/'src/morai_bringup/config/vehicle.yaml').read_text())['path_tracker']['ros__parameters']
    envelope=VehicleEnvelope(**{k:config[k] for k in ('front','rear','half_width','wheelbase','max_steer_deg','steering_command_limit')})
    overlaps=[ob['id'] for ob in objects if collides(pose[None,:2],pose[None,2],[ob],envelope)]
    report={'source':str(args.snapshot),'offline_only':True,'pose_time_delta_s':stamp_seconds(state.header.stamp)-when,
            'raw_obstacles':len(raw.objects),'canonical_obstacles':len(objects),'overlapping_track_ids':overlaps,
            'safety':braking_envelope(pose,objects,envelope,30/3.6),
            'partial_observation_ids':[ob['id'] for ob in objects if ob['partial']]}
    if args.output:args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
