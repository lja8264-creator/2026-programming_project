#!/usr/bin/env python3
"""Read-only live wall-marker geometry/diagnostics capture; no vehicle commands."""
import os,time,json,collections
from pathlib import Path
os.environ.setdefault('ROS_DOMAIN_ID','13')
import rclpy
from visualization_msgs.msg import MarkerArray,Marker
from diagnostic_msgs.msg import DiagnosticArray
rclpy.init();n=rclpy.create_node('wall_display_audit');stats=collections.Counter();latest={};heights=[]
def boxes(msg):
 stats['marker_messages']+=1
 walls=[m for m in msg.markers if m.action==Marker.ADD and m.ns=='structure_outlines']
 stats['max_wall_faces']=max(stats['max_wall_faces'],len(walls))
 for m in walls:
  stats['wall_face_observations']+=1
  if len(m.points)!=8:stats['non_face_blue_geometry']+=1
  if m.points:heights.append(max(p.z for p in m.points)-min(p.z for p in m.points))
 stats['sparse_structure_point_markers']+=sum(m.action==Marker.ADD and m.ns=='structure_observations' for m in msg.markers)
def status(msg):
 if msg.status:latest.update({v.key:v.value for v in msg.status[0].values})
subs=[n.create_subscription(MarkerArray,'/map_scene/obstacles',boxes,10),n.create_subscription(DiagnosticArray,'/map_scene/status',status,10)]
end=time.monotonic()+15
while time.monotonic()<end:rclpy.spin_once(n,timeout_sec=.02)
report={'sample_seconds':15,'counts':dict(stats),'minimum_observed_wall_height_m':min(heights) if heights else None,'latest_hidden_offroute_structures':latest.get('hidden_offroute_structures'),'latest_static_wall_segments':latest.get('static_wall_segments'),'latest_scene_processing_ms':latest.get('scene_processing_ms'),'vehicle_commands_sent':False,'note':'Marker data only; not proof of real-world geometric accuracy or absence of all tracking errors.'}
ws=Path(__file__).resolve().parents[1];(ws/'verification/static_wall_display_live.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));n.destroy_node();rclpy.shutdown()
