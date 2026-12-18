#!/usr/bin/env python3
"""Deterministic replay of recorded real camera/source-pose pairs; ROS-free."""
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/morai_camera'))
from morai_camera.parking_core import load_cameras,GroundView,marking_candidates
from morai_camera.parking_pose_fusion import PoseTimeline,GroundAnchor,WorldPaintEvidence,WorldSlotTracker
from morai_camera.parking_selection import polygon_overlap


def run(args):
    cv2.setNumThreads(1)
    rows=[json.loads(l) for l in (args.recording/'observations.jsonl').read_text().splitlines()]
    poses=sorted([r['data'] for r in rows if r['kind']=='source_pose'],key=lambda p:p['stamp_sec'])
    images=sorted([r['data'] for r in rows if r['kind']=='image' and r['data']['camera']==args.camera],key=lambda p:p['stamp_sec'])[::args.stride]
    if args.limit:images=images[:args.limit]
    model=load_cameras(args.recording/'sensor.json')[args.camera]
    reference=json.loads((args.recording/'metadata.json').read_text())['camera_reference_ground_plane']
    timeline=PoseTimeline();anchor=None;bank=WorldPaintEvidence();tracker=WorldSlotTracker();index=0
    frames=[];fused=[];faults={};detector=None
    if args.weights:
        import torch
        torch.set_num_threads(1)
        from ultralytics import YOLO
        detector=YOLO(str(args.weights))
    args.output.mkdir(parents=True,exist_ok=True)
    for i,record in enumerate(images):
        stamp=record['stamp_sec']+args.offset
        while index<len(poses) and (not timeline.rows or timeline.rows[-1].stamp<stamp):
            p=poses[index];timeline.add(p['stamp_sec'],p['position'],p['quaternion'],p['frame'],p['speed_mps']);index+=1
        try:pose=timeline.at(stamp)
        except ValueError as e:
            faults[str(e)]=faults.get(str(e),0)+1;continue
        if anchor is None or anchor.generation!=pose.generation:
            anchor=GroundAnchor(pose,reference);bank.reset();tracker.reset()
        ground=GroundView(model,anchor.body_plane(pose));image=cv2.imread(str(args.recording/record['file']))
        bev,paint,weak_paint,endpoint_visible=ground.warp(image,include_weak=True);blocked=np.zeros_like(paint)
        if detector is not None:
            prediction=detector.predict(image,classes=[0,1,2,3,5,7],conf=.3,imgsz=416,device='cpu',verbose=False)[0]
            image_block=np.zeros(image.shape[:2],np.uint8)
            for a,b,c,d in prediction.boxes.xyxy.cpu().numpy():cv2.rectangle(image_block,(int(a),int(b)),(int(c),int(d)),255,-1)
            blocked=cv2.remap(image_block,ground.map_x,ground.map_y,cv2.INTER_NEAREST)
        visible=ground.valid.copy();visible[blocked>0]=0
        current=[tracker.strict_candidate(c) for c in marking_candidates(paint,valid_mask=ground.valid)];candidates=list(current)
        output=bank.update_world(paint,visible,blocked,stamp,ground,pose,weak_paint,endpoint_visible)
        if output is not None:
            for raw in bank.local_candidates(ground,pose):
                c=bank.verify(raw)
                if not c.get('temporal_verified'):continue
                c=bank.to_body_candidate(c,ground,pose,anchor)
                if any(r.get('extent_complete') and polygon_overlap(r['polygon_bev'],c['polygon_bev'])>.55 for r in current):continue
                candidates.append(c)
        candidates+=tracker.reobserved(stamp,ground,pose,anchor,bank,cv2.bitwise_or(paint,weak_paint),visible)
        polygons=[]
        for c in candidates:
            body=ground.to_ground(c['polygon_bev']);z=np.c_[body,np.ones(len(body))]@ground.plane
            polygons.append((np.c_[body,z]@pose.rotation.T+pose.position)[:,:2])
        tracks=tracker.update(candidates,stamp,polygons);summary=[]
        for c in tracks:
            body=ground.to_ground(c['polygon_bev']);pixels,valid=ground.project(body)
            if not valid.all():continue
            entry=dict(id=c['id'],state=c['state'],temporal_verified=c.get('temporal_verified',False),
                world_corners=c['world_corners'],observed_edges=c['observed_edges'],
                extent_complete=c['extent_complete'],width_m=c['width_m'],depth_m=c['depth_m'],
                open_ends_verified=c.get('open_ends_verified',False),
                confidence=c['confidence'],occupancy=c.get('occupancy','UNKNOWN') if detector else 'UNKNOWN',
                observation_source=c.get('observation_source','DETECTION'),prediction_age_sec=c.get('prediction_age_sec',0.),
                accumulated_frames=c.get('accumulated_frames',1),viewpoint_span_m=c.get('viewpoint_span_m',0.))
            summary.append(entry)
            if c.get('temporal_verified') and c['state']=='MARKING_CONFIRMED':
                fused.append(dict(stamp_sec=stamp,frame=record['file'],slot=entry))
                if len(fused)==1:
                    annotated=image.copy()
                    cv2.polylines(annotated,[np.rint(pixels).astype(np.int32)],True,(255,220,0),2)
                    cv2.putText(annotated,'FUSED - source-time vehicle pose',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),3)
                    cv2.putText(annotated,'FUSED - source-time vehicle pose',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,220,0),1)
                    cv2.imwrite(str(args.output/'first_fused.png'),annotated)
                    cv2.imwrite(str(args.output/'first_fused_world_paint.png'),bank.supported)
                    (args.output/'first_fused.json').write_text(json.dumps(fused[-1],indent=2))
        frames.append(dict(stamp_sec=stamp,file=record['file'],slots=summary,bank=bank.report(),pose_bracket_gap=pose.bracket_gap))
        if i%100==0:print('processed',i,'fused',len(fused),'alignment_rejected',bank.rejected_alignment,flush=True)
    report=dict(scope='Recorded real images and native source-time poses; original intervals, no vehicle commands',
        source_recording=str(args.recording),camera=args.camera,frames=len(frames),offset_sec=args.offset,
        object_detector=bool(detector),fused_confirmed_frames=len(fused),fused=fused,faults=faults,observations=frames)
    (args.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print('RESULT',len(frames),'frames, FUSED confirmed',len(fused),'faults',faults,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('recording',type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--camera',default='left');p.add_argument('--limit',type=int,default=0);p.add_argument('--stride',type=int,default=1)
    p.add_argument('--offset',type=float,default=0.);p.add_argument('--weights',type=Path)
    run(p.parse_args())
