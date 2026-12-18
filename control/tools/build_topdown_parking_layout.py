#!/usr/bin/env python3
"""Digitized user top-down photo -> registered, continuous RViz line geometry.

Pixel control points and paint polylines are explicitly reviewable below. No
image-generation model, inferred equal divisions, or parking permission data.
"""
import json
import math
from pathlib import Path
import cv2
import numpy as np

root=Path(__file__).resolve().parents[1]
rows={r['idx']:r for r in json.loads((root/'src/morai_navigation/maps/katri/parking_space_set.json').read_text())}
controls={
 'A5256W000005':[[180,45],[180,20],[508,22],[508,49]],
 'A5256W000007':[[122,127],[121,184],[66,183],[67,126]],
 'A5256W000008':[[121,207],[121,236],[64,236],[64,206]],
 'A5256W000011':[[535,135],[589,135],[589,192],[535,192]],
 'A5256W000013':[[535,390],[589,390],[589,447],[535,447]],
 'A5256W000014':[[676,328],[535,327],[535,302],[676,302]],
 'A5256W000015':[[677,279],[536,278],[536,253],[677,253]],
 'A5256W000016':[[373,515],[371,571],[219,570],[220,512]],
}
world=np.vstack([np.array(rows[k]['points'][:4])[:,:2] for k in controls])
pixels=np.vstack(list(controls.values())).astype(float)
world_to_pixel,inliers=cv2.findHomography(world,pixels,cv2.RANSAC,3.)
if world_to_pixel is None or inliers.sum()<24:raise RuntimeError('Insufficient map/photo correspondences')
pixel_to_world=np.linalg.inv(world_to_pixel)
error=np.linalg.norm(cv2.perspectiveTransform(world[None],world_to_pixel)[0]-pixels,axis=1)
polylines=[]
def line(name,points,kind='parking_paint'):
 polylines.append(dict(name=name,pixel_points=points,kind=kind))
def box(name,points):line(name,points+[points[0]])
# Northern parallel-parking strip: actual shared divider locations.
box('north_strip',[[180,20],[508,22],[508,49],[180,45]])
for i,(x,y0,y1) in enumerate([(238,20,46),(306,21,47),(373,21,48),(441,22,49)]):line(f'north_divider_{i}',[[x,y0],[x,y1]])
# West side: preserve actual openings and shared boundaries.
box('west_upper_pair',[[67,126],[122,127],[121,184],[66,183]])
line('west_upper_divider',[[67,155],[121,156]])
box('west_single',[[64,206],[121,207],[121,236],[64,236]])
box('west_middle',[[63,263],[120,264],[118,406],[61,406]])
for i,y in enumerate([291,319]):line(f'west_middle_divider_{i}',[[62,y],[119,y+1]])
box('west_lower_single',[[60,425],[119,426],[118,456],[59,455]])
line('west_lower_open_back',[[59,476],[58,532]])
for i,(y,x) in enumerate([(476,117),(504,116),(532,117)]):line(f'west_lower_open_{i}',[[59 if i<2 else 58,y],[x,y+1]])
for i,(x,y) in enumerate([(117,477),(116,505),(117,533)]):line(f'west_lower_open_tip_{i}',[[x,y-6],[x,y]])
# Upper staggered angled double row: independent visible end caps and shared sides.
for i,points in enumerate([
 [[276,121],[331,220]],[[301,107],[365,220]],[[333,108],[398,220]],[[366,108],[423,207]],
 [[276,121],[301,107]],[[309,121],[333,108]],[[342,122],[366,108]],
 [[331,220],[357,206]],[[365,220],[390,207]],[[398,220],[423,207]],
 [[304,170],[329,157]],[[337,170],[362,157]],[[369,171],[395,158]],
]):line(f'upper_angled_{i}',points)
# Wheelchair bay and adjacent access hatching are paint, not ordinary parking targets.
box('upper_accessible_outline',[[255,162],[278,149],[307,195],[284,208]])
line('upper_access_strip_edge',[[282,145],[312,192]],'access_hatching')
for i,(a,b) in enumerate([
 ([281,151],[285,143]),([285,160],[290,151]),([290,169],[295,160]),
 ([295,178],[300,169]),([300,187],[305,178]),([305,195],[310,187])
]):line(f'upper_access_hatch_{i}',[a,b],'access_hatching')
# Middle island: actual shared rectangular boundaries and narrow striped access band.
box('middle_row',[[224,281],[412,281],[412,338],[224,338]])
for i,x in enumerate([250,262,290,319,347,375]):line(f'middle_divider_{i}',[[x,281],[x,338]])
for i,y in enumerate(range(291,339,11)):line(f'middle_hatch_{i}',[[251,y],[261,y-10]],'access_hatching')
# Southern staggered row, five angled bays.
for i,points in enumerate([
 [[229,373],[257,421]],[[252,360],[287,421]],[[283,360],[317,422]],
 [[313,360],[347,423]],[[344,361],[378,424]],[[374,362],[402,410]],
 [[229,373],[252,360]],[[260,373],[283,360]],[[291,373],[313,360]],
 [[322,374],[344,361]],[[352,375],[374,362]],
 [[257,421],[280,408]],[[287,421],[309,409]],[[317,422],[339,409]],
 [[347,423],[369,410]],[[378,424],[402,410]],
]):line(f'lower_angled_{i}',points)
# Bottom row is open toward the aisle: no fabricated closing edge.
line('south_u_outline',[[221,513],[219,569],[371,571],[374,515]])
for i,(a,b) in enumerate([([253,513],[251,569]),([285,514],[283,570]),([290,514],[289,570]),([318,514],[316,570]),([346,515],[343,571])]):line(f'south_divider_{i}',[a,b])
for i,y in enumerate(range(521,570,8)):line(f'south_hatch_{i}',[[284,y],[290,y-7]],'access_hatching')
# Eastern wing: pairs, two parallel bays, three short bays, and angled end bays.
box('east_upper_pair',[[535,135],[589,135],[589,192],[535,192]])
line('east_upper_divider',[[562,135],[562,192]])
box('east_upper_diagonal',[[659,161],[679,180],[636,220],[617,200]])
box('east_parallel_pair',[[536,253],[677,253],[677,279],[536,279]])
line('east_parallel_divider',[[605,253],[605,279]])
box('east_short_row',[[535,302],[676,302],[676,328],[535,328]])
for x in [582,629]:line(f'east_short_divider_{x}',[[x,302],[x,328]])
box('east_lower_pair',[[535,390],[589,390],[589,447],[535,447]])
line('east_lower_divider',[[562,390],[562,447]])
box('east_lower_diagonal',[[628,373],[669,412],[650,431],[608,391]])
# All endpoints shared in pixel space remain shared after projective registration.
segments=[]
for item in polylines:
 points=cv2.perspectiveTransform(np.array(item['pixel_points'],float)[None],pixel_to_world)[0]
 for a,b in zip(points,points[1:]):
  count=max(1,math.ceil(float(np.linalg.norm(b-a))/20.))
  for lo,hi in zip(np.linspace(0,1,count+1)[:-1],np.linspace(0,1,count+1)[1:]):
   segment=np.array([a+(b-a)*lo,a+(b-a)*hi])
   segments.append(dict(points=segment.tolist(),length_m=float(np.linalg.norm(segment[1]-segment[0])),
    name=item['name'],kind=item['kind'],source='USER_TOPDOWN_MANUAL_TRACE'))
special_spaces=[]
for name,kind,polygon in [
 ('upper_accessible','accessible',[[255,162],[278,149],[307,195],[284,208]]),
 ('middle_left_accessible','accessible',[[224,281],[250,281],[250,338],[224,338]]),
 ('middle_right_accessible','accessible',[[375,281],[412,281],[412,338],[375,338]]),
 ('middle_pregnancy','pregnancy',[[347,281],[375,281],[375,338],[347,338]]),
]:
 transformed=cv2.perspectiveTransform(np.array(polygon,float)[None],pixel_to_world)[0]
 special_spaces.append(dict(name=name,kind=kind,pixel_polygon=polygon,polygon=transformed.tolist()))
# Individually traced STANDARD angled bays; reserved spaces and hatching
# are never included in this selectable registry.
angled_pixels=[
 [[276,121],[304,170],[329,157],[301,107]],
 [[304,170],[331,220],[357,206],[329,157]],
 [[309,121],[337,170],[362,157],[333,108]],
 [[337,170],[365,220],[390,207],[362,157]],
 [[342,122],[369,171],[395,158],[366,108]],
 [[369,171],[398,220],[423,207],[395,158]],
 [[229,373],[257,421],[280,408],[252,360]],
 [[260,373],[287,421],[309,409],[283,360]],
 [[291,373],[317,422],[339,409],[313,360]],
 [[322,374],[347,423],[369,410],[344,361]],
 [[352,375],[378,424],[402,410],[374,362]],
]
selectable_bays=[]
for index,polygon in enumerate(angled_pixels):
 transformed=cv2.perspectiveTransform(np.array(polygon,float)[None],pixel_to_world)[0]
 selectable_bays.append(dict(id=f'angled_{index+1:02d}',kind='standard_angled',
     entrance_edge=3 if index<6 and index%2==0 else 1,
     pixel_polygon=polygon,polygon=transformed.tolist(),occupancy='UNKNOWN'))
metadata=dict(schema_version=1,frame_id='mgeo_local',map_id=1,source='USER_TOPDOWN_MANUAL_TRACE_NOT_PARKING_PERMISSION',
 image_size_px=[817,601],control_regions=controls,control_inliers=int(inliers.sum()),control_total=len(inliers),
 control_inlier_rms_px=float(np.sqrt(np.mean(error[inliers.ravel()>0]**2))),
 world_to_pixel=world_to_pixel.tolist(),pixel_to_world=pixel_to_world.tolist(),polylines=polylines,lines=segments,special_spaces=special_spaces,selectable_bays=selectable_bays)
output=root/'config/topdown_parking_lines.json';output.write_text(json.dumps(metadata,indent=2))
canvas=np.full((601,817,3),(28,31,35),np.uint8)
for space in special_spaces:
 color=(100,50,15) if space['kind']=='accessible' else (85,30,95)
 cv2.fillConvexPoly(canvas,np.array(space['pixel_polygon'],np.int32),color)
for item in polylines:
 color=(245,245,245) if item['kind']=='parking_paint' else (80,190,255)
 cv2.polylines(canvas,[np.array(item['pixel_points'],np.int32)],False,color,2,cv2.LINE_AA)
for space in special_spaces:
 color=(255,140,40) if space['kind']=='accessible' else (190,90,255)
 cv2.polylines(canvas,[np.array(space['pixel_polygon'],np.int32)],True,color,2,cv2.LINE_AA)
cv2.imwrite(str(root/'verification/topdown_parking_layout.png'),canvas)
print(json.dumps(dict(output=str(output),polylines=len(polylines),line_segments=len(segments),
 control_inliers=int(inliers.sum()),control_inlier_rms_px=metadata['control_inlier_rms_px']),indent=2))
