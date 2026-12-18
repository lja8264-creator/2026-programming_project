#!/usr/bin/env python3
"""Reconstruct observed white ground paint; never invent bay partitions."""
import argparse
import json
import hashlib
import math
from pathlib import Path
import cv2
import numpy as np
from morai_camera.parking_core import load_cameras,GroundView,_segments

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('recording',type=Path)
parser.add_argument('--sensor-file',type=Path,default=Path('config/parking_sensor_last.json'))
parser.add_argument('--output',type=Path,default=Path('config/observed_parking_lines.json'))
args=parser.parse_args();cv2.setNumThreads(1)
poses=[];planes=[];images=[];sensor_hashes=set()
for line in (args.recording/'observations.jsonl').open():
 row=json.loads(line);d=row['data']
 if row['kind']=='vehicle_state' and d['status']==1:
  q=d['quaternion'];yaw=math.atan2(2*(q[3]*q[2]+q[0]*q[1]),1-2*(q[1]**2+q[2]**2))
  poses.append((d['stamp_sec'],*d['position'][:2],yaw,d['map_id']))
 elif row['kind']=='/parking/mission_status' and d.get('ground_plane') is not None:
  planes.append((d['stamp_sec'],*d['ground_plane']))
 elif row['kind']=='image':images.append(d)
 elif row['kind']=='/parking/slots' and d.get('sensor_sha256'):sensor_hashes.add(d['sensor_sha256'])
poses=np.array(poses);planes=np.array(planes)
if len(poses)<2 or not len(planes):raise SystemExit('Missing valid pose/ground observations')
if sensor_hashes!={hashlib.sha256(args.sensor_file.read_bytes()).hexdigest()}:raise SystemExit('Recorded camera preset does not match calibration')
if np.any(poses[:,4]!=1):raise SystemExit('This paint map must contain KATRI map 1 only')
# Stable sort/dedup exact observation times.
poses=poses[np.argsort(poses[:,0])];poses=poses[np.r_[True,np.diff(poses[:,0])>0]]
planes=planes[np.argsort(planes[:,0])]
resolution=.04;origin=np.floor((poses[:,1:3].min(axis=0)-16)/resolution)*resolution
size=np.ceil((poses[:,1:3].max(axis=0)+16-origin)/resolution).astype(int)
if np.prod(size)>15_000_000:raise SystemExit('Recording extent too large')
votes=np.zeros((size[1],size[0]),np.uint16);coverage=np.zeros_like(votes)
workspace=Path(__file__).resolve().parents[1]
regions=json.loads((workspace/'src/morai_navigation/maps/katri/parking_space_set.json').read_text())
roi=np.zeros_like(votes,np.uint8)
for row in regions:
 p=np.array(row['points'])[:,:2]
 cv2.fillPoly(roi,[np.rint((p-origin)/resolution).astype(np.int32)],255)
roi=cv2.dilate(roi,np.ones((13,13),np.uint8))  # Display margin only, never parking permission.
models=load_cameras(args.sensor_file);views={k:GroundView(v) for k,v in models.items()}
rays={}
for name,view in views.items():
 uv=np.column_stack((view.map_x.ravel(),view.map_y.ravel(),np.ones(view.map_x.size)))
 rays[name]=(uv@np.linalg.inv(models[name].intrinsic).T)@models[name].optical_to_vehicle.T
used=0;rejected={};last_camera={}
for index,item in enumerate(images):
 name=item['camera'];stamp=item['stamp_sec']
 if name not in models or stamp-last_camera.get(name,0)<.9:continue
 last_camera[name]=stamp
 i=int(np.searchsorted(poses[:,0],stamp))
 if not 0<i<len(poses) or poses[i,0]-poses[i-1,0]>.25 or poses[i,4]!=poses[i-1,4]:
  rejected['pose_gap']=rejected.get('pose_gap',0)+1;continue
 a,b=poses[i-1],poses[i];f=(stamp-a[0])/(b[0]-a[0]);xy=a[1:3]+f*(b[1:3]-a[1:3]);yaw=a[3]+f*((b[3]-a[3]+np.pi)%(2*np.pi)-np.pi)
 j=int(np.argmin(abs(planes[:,0]-stamp)))
 if abs(planes[j,0]-stamp)>.5:continue
 plane=planes[j,1:];model=models[name];view=views[name]
 image=cv2.imread(str(args.recording/item['file']))
 if image is None:continue
 _,mask=view.warp(image)
 sampled=np.zeros_like(mask);sampled[::2,::2]=view.valid[::2,::2]
 indices=np.flatnonzero(sampled.ravel()>0)
 paint=mask.ravel()[indices]>0
 r=rays[name][indices];den=r[:,2]-r[:,:2]@plane[:2]
 numerator=model.position[:2]@plane[:2]+plane[2]-model.position[2]
 good=den<-.04;r=r[good];den=den[good];paint=paint[good]
 local=model.position+r*(numerator/den)[:,None]
 distance=np.linalg.norm(local[:,:2],axis=1)
 body=(local[:,0]>-1.1)&(local[:,0]<3.8)&(np.abs(local[:,1])<1.15)
 good=(distance<16)&~body;local=local[good];paint=paint[good]
 c,s=math.cos(yaw),math.sin(yaw);rotation=np.array([[c,-s],[s,c]])
 world=local[:,:2]@rotation.T+xy
 pixels=np.floor((world-origin)/resolution).astype(np.int32)
 good=(pixels[:,0]>=0)&(pixels[:,0]<size[0])&(pixels[:,1]>=0)&(pixels[:,1]<size[1]);pixels=pixels[good];paint=paint[good]
 if len(pixels):
  good=roi[pixels[:,1],pixels[:,0]]>0;pixels=pixels[good];paint=paint[good]
  for selected,target in ((pixels,coverage),(pixels[paint],votes)):
   frame_mask=np.zeros_like(roi);frame_mask[selected[:,1],selected[:,0]]=1
   frame_mask=cv2.dilate(frame_mask,np.ones((3,3),np.uint8))
   target[:]+=frame_mask.astype(np.uint16)
 used+=1
 if used%100==0:print('Projected',used,'frames',flush=True)
ratio=votes/np.maximum(coverage,1)
mask=np.where((coverage>=8)&(ratio>=.5),255,0).astype(np.uint8)
mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
raw=cv2.HoughLinesP(cv2.Canny(mask,50,150),1,np.pi/720,threshold=22,
 minLineLength=round(.7/resolution),maxLineGap=round(.16/resolution))
segments=[]
if raw is not None:
 for candidate in sorted((a.reshape(2,2).astype(float) for a in raw[:,0]),key=lambda a:-np.linalg.norm(a[1]-a[0]))[:1600]:
  vector=candidate[1]-candidate[0];vector/=np.linalg.norm(vector)
  merged=False
  for index,old in enumerate(segments):
   direction=old[1]-old[0];direction/=np.linalg.norm(direction);normal=np.array([-direction[1],direction[0]])
   if abs(vector@direction)<math.cos(math.radians(2.5)):continue
   if np.max(np.abs((candidate-old[0])@normal))*resolution>.12:continue
   a=candidate@direction;b=old@direction
   if max(a.min(),b.min())-min(a.max(),b.max())>.18/resolution:continue
   lo=min(a.min(),b.min());hi=max(a.max(),b.max())
   offset=(np.mean(candidate@normal)+np.mean(old@normal))*.5
   segments[index]=np.array([lo*direction+offset*normal,hi*direction+offset*normal]);merged=True;break
  if not merged:segments.append(candidate)
lines=[]
for segment in segments:
 points=segment*resolution+origin
 length=float(np.linalg.norm(points[1]-points[0]))
 if length<.65:continue
 lines.append(dict(points=points.tolist(),length_m=length,source='MULTIVIEW_CAMERA_WHITE_PAINT'))
result=dict(schema_version=1,frame_id='mgeo_local',map_id=1,source_recording=str(args.recording),
 source='OBSERVED_WHITE_PAINT_NOT_PARKING_PERMISSION',images_used=used,images_available=len(images),
 resolution_m=resolution,minimum_observations=8,minimum_paint_ratio=.5,rejections=rejected,lines=lines)
args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2))
np.savez_compressed(args.recording/'paint_map.npz',votes=votes,coverage=coverage,origin=origin,resolution=resolution,roi=roi)
canvas=np.full((*votes.shape,3),(28,31,35),np.uint8)
canvas[mask>0]=(235,235,235)
for row in regions:
 p=np.rint((np.array(row['points'])[:,:2]-origin)/resolution).astype(np.int32)
 cv2.polylines(canvas,[p],True,(120,110,65),1)
for segment in segments:
 cv2.line(canvas,tuple(segment[0].astype(int)),tuple(segment[1].astype(int)),(0,190,255),1)
cv2.imwrite(str(args.recording/'paint_map.png'),cv2.flip(canvas,0))
print(json.dumps(dict(images_used=used,line_count=len(lines),output=str(args.output),preview=str(args.recording/'paint_map.png'))),flush=True)
