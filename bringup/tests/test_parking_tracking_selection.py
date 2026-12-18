"""Identity, current paint evidence, ego-motion, and preview-only selection."""
import copy
import cv2
import numpy as np
import pytest

from morai_camera.parking_tracking import EvidenceTracker,GroundMotionTracker,align_polygon
from morai_camera.parking_selection import NearestSlotSelector


def candidate():
    return dict(polygon_bev=np.array([[160.,70.],[160.,195.],[223.,195.],[223.,70.]]),
        width_m=2.52,depth_m=5.,painted_edges=4,observed_edges=[True]*4,
        confidence=1.,extent_complete=True)


def marking_mask(c):
    mask=np.zeros((300,500),np.uint8)
    cv2.polylines(mask,[np.rint(c['polygon_bev']).astype(np.int32)],True,255,3)
    return mask


IDENTITY=np.array([[1.,0.,0.],[0.,1.,0.]])


def confirmed_tracker():
    tracker=EvidenceTracker();c=candidate();mask=marking_mask(c)
    for stamp in [1.,1.2,1.4]:
        result=tracker.update([copy.deepcopy(c)],stamp,stamp,motion=IDENTITY,mask=mask)
    return tracker,c,mask,result[0]['id']


def test_corner_reversal_preserves_identity_and_open_edge():
    tracker,c,mask,identifier=confirmed_tracker()
    c['observed_edges']=[True,True,True,False]
    polygon,edges=align_polygon(c['polygon_bev'][[2,1,0,3]],c['polygon_bev'],[True,True,False,True])
    assert polygon==pytest.approx(c['polygon_bev']) and edges==c['observed_edges']
    reverse=dict(c,polygon_bev=c['polygon_bev'][::-1])
    result=tracker.update([reverse],1.6,1.6,motion=IDENTITY,mask=mask)
    assert result[0]['id']==identifier and result[0]['observations']==4


def test_smoothed_geometry_reduces_jitter_without_leaving_current_paint():
    tracker=EvidenceTracker();c=candidate();mask=marking_mask(c)
    raw=[];filtered=[]
    for i in range(30):
        noisy=copy.deepcopy(c);noisy['polygon_bev']+=np.array([2. if i%2 else -2.,0.])
        stamp=1+i*.2
        result=tracker.update([noisy],stamp,stamp,motion=IDENTITY,mask=mask)
        raw.append(noisy['polygon_bev'].mean(axis=0)[0]);filtered.append(result[0]['polygon_bev'].mean(axis=0)[0])
    assert np.std(filtered[5:])<np.std(raw[5:])*.6
    assert result[0]['geometry_smoothed']


def test_verified_motion_predicts_geometry_before_smoothing():
    tracker,c,mask,identifier=confirmed_tracker()
    motion=IDENTITY.copy();motion[0,2]=20.
    moved=copy.deepcopy(c);moved['polygon_bev'][:,0]+=20.
    result=tracker.update([moved],1.6,1.6,motion=motion,mask=marking_mask(moved))
    assert result[0]['id']==identifier
    assert result[0]['polygon_bev']==pytest.approx(moved['polygon_bev'])


def test_missed_detector_requires_new_paint_and_expires_since_full_detection():
    tracker,c,mask,identifier=confirmed_tracker()
    result=tracker.update([],1.6,1.6,motion=IDENTITY,mask=mask)
    assert result[0]['id']==identifier and result[0]['observation_source']=='PAINT_RECHECK'
    assert result[0]['observations']==3
    tracker.update([],1.8,1.8,motion=IDENTITY,mask=mask)
    tracker.update([],2.,2.,motion=IDENTITY,mask=mask)
    assert tracker.update([],2.2,2.2,motion=IDENTITY,mask=mask)==[]


@pytest.mark.parametrize('failure',['paint_gone','no_motion','stale','future','invalid_motion'])
def test_tracking_never_displays_missing_or_unvalidated_evidence(failure):
    tracker,c,mask,_=confirmed_tracker();motion=IDENTITY;stamp=now=1.6
    if failure=='paint_gone':mask=np.zeros_like(mask)
    elif failure=='no_motion':motion=None
    elif failure=='stale':now=3.
    elif failure=='future':stamp=3.
    else:motion=np.full((2,3),np.nan)
    assert tracker.update([],stamp,now,motion=motion,mask=mask)==[]


def test_lost_motion_does_not_apply_one_step_flow_to_older_track():
    tracker,c,mask,_=confirmed_tracker()
    assert tracker.update([],1.6,1.6,motion=None,mask=mask)==[]
    assert tracker.update([],1.8,1.8,motion=IDENTITY,mask=mask)==[]


def test_ground_motion_fits_paint_translation_and_rejects_frame_gap():
    mask=np.zeros((300,500),np.uint8)
    for x in [85,155,225,295]:
        cv2.line(mask,(x,65),(x,200),255,3)
        cv2.line(mask,(x,200),(x+55,200),255,3)
    rng=np.random.default_rng(9);gray=rng.integers(30,60,mask.shape,dtype=np.uint8);gray[mask>0]=230
    bev=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
    expected=cv2.getRotationMatrix2D((250,150),2.,1.);expected[:,2]+=[4.,3.]
    moved=cv2.warpAffine(bev,expected,(500,300));moved_mask=cv2.warpAffine(mask,expected,(500,300))
    motion=GroundMotionTracker()
    assert motion.update(bev,mask,1.) is None
    actual=motion.update(moved,moved_mask,1.2)
    assert actual is not None and motion.inliers>=8
    corners=np.array([[100.,100.],[300.,200.]])
    assert corners@actual[:,:2].T+actual[:,2]==pytest.approx(corners@expected[:,:2].T+expected[:,2],abs=.7)
    assert motion.update(moved,moved_mask,2.) is None


def test_native_image_flow_preserves_metric_motion_under_perspective():
    rng=np.random.default_rng(17)
    texture=rng.integers(20,180,(300,500),dtype=np.uint8)
    texture=cv2.GaussianBlur(texture,(3,3),0)
    ground=cv2.cvtColor(texture,cv2.COLOR_GRAY2BGR)
    perspective=np.array([[.9,.12,35.],[0.,.8,15.],[0.,-.0007,1.]])
    inverse=np.linalg.inv(perspective)
    expected=cv2.getRotationMatrix2D((250,150),1.,1.);expected[:,2]+=[3.,2.]
    image=cv2.warpPerspective(ground,perspective,(640,480))
    moved=cv2.warpPerspective(cv2.warpAffine(ground,expected,(500,300)),perspective,(640,480))
    visible=cv2.warpPerspective(np.full((300,500),255,np.uint8),perspective,(640,480))
    tracker=GroundMotionTracker()
    tracker.update(image,visible,1.,feature_mask=visible,image_to_bev=inverse)
    actual=tracker.update(moved,visible,1.2,feature_mask=visible,image_to_bev=inverse)
    assert actual is not None
    points=np.array([[100.,100.],[300.,200.]])
    assert points@actual[:,:2].T+actual[:,2]==pytest.approx(points@expected[:,:2].T+expected[:,2],abs=.7)
    # Objects / no visible ground cannot furnish current motion support.
    assert tracker.update(moved,visible,1.4,feature_mask=np.zeros_like(visible),image_to_bev=inverse) is None


def slot(identifier,x,y=0.,stamp=1.,**overrides):
    corners=np.array([[x-2.,y-1.],[x+2.,y-1.],[x+2.,y+1.],[x-2.,y+1.]])
    value=dict(id=identifier,camera='right',state='MARKING_CONFIRMED',extent_complete=True,
        occupancy='UNKNOWN',confidence=.9,input_stamp_sec=stamp,
        center_ground_estimate_m=[x,y],corners_ground_estimate_m=corners.tolist())
    value.update(overrides);return value


def test_nearest_preview_uses_vehicle_coordinates_and_never_authorizes_parking():
    selector=NearestSlotSelector();r=selector.update([slot('a',5),slot('b',2,2),slot('c',-3)],1.)
    assert r['nearest_observed']['id']=='b' and r['selected_preview']['id']=='b'
    assert r['selected_preview']['distance_estimate_m']==pytest.approx(np.sqrt(8))
    assert r['parkable_target'] is None and not r['ready_for_parking']
    assert 'OCCUPANCY_NOT_VERIFIED' in r['blocking_reasons']


@pytest.mark.parametrize('overrides',[dict(state='CANDIDATE'),dict(extent_complete=False),
    dict(occupancy='OCCUPIED'),dict(input_stamp_sec=0.),dict(input_stamp_sec=2.),
    dict(center_ground_estimate_m=[float('nan'),0.]),dict(confidence=.5),dict(confidence=float('nan'))])
def test_unusable_slots_are_not_selected(overrides):
    selector=NearestSlotSelector();r=selector.update([slot('a',2,**overrides)],1.)
    assert r['selected_preview'] is None and r['parkable_target'] is None


def test_duplicate_cameras_do_not_count_same_bay_twice():
    r=NearestSlotSelector().update([slot('a',3),slot('b',3.1),slot('c',8)],1.)
    assert r['unique_candidates']==2


def test_same_bay_in_another_camera_does_not_replace_selected_source():
    selector=NearestSlotSelector();selector.update([slot('a',4)],1.)
    for now in [1.2,1.4,1.6,1.8]:
        r=selector.update([slot('a',4,stamp=now),slot('b',3.4,stamp=now)],now)
    assert r['selected_preview']['id']=='a' and r['unique_candidates']==1


def test_small_distance_noise_does_not_switch_selected_target():
    selector=NearestSlotSelector();selector.update([slot('a',4),slot('b',0,5)],1.)
    r=selector.update([slot('a',4.2,stamp=1.2),slot('b',0,4.1,stamp=1.2)],1.2)
    assert r['nearest_observed']['id']=='b' and r['selected_preview']['id']=='a'


def test_clearly_closer_challenger_needs_distinct_observations():
    selector=NearestSlotSelector();selector.update([slot('a',4),slot('b',0,6)],1.)
    newer=[slot('a',4,stamp=1.2),slot('b',0,2,stamp=1.2)]
    for now in [1.2,1.21,1.22,1.23]:
        assert selector.update(newer,now)['selected_preview']['id']=='a'
    for now in [1.4,1.6]:
        newer=[slot('a',4,stamp=now),slot('b',0,2,stamp=now)]
        r=selector.update(newer,now)
    assert r['selected_preview']['id']=='b'


def test_missing_or_occupied_selected_target_clears_immediately():
    selector=NearestSlotSelector();selector.update([slot('a',3)],1.)
    assert selector.update([],1.2)['selected_preview'] is None
    selector.update([slot('a',3,stamp=1.4)],1.4)
    assert selector.update([slot('a',3,stamp=1.6,occupancy='OCCUPIED')],1.6)['selected_preview'] is None


def test_camera_occupancy_uses_image_objects_and_requires_visible_bay():
    from morai_camera.parking_selection import visual_slot_occupancy
    polygon=[[100,100],[300,100],[300,300],[100,300]]
    assert visual_slot_occupancy(polygon,[],(480,640,3))=='VISUALLY_CLEAR'
    assert visual_slot_occupancy(polygon,[[130,120,270,290]],(480,640,3))=='OCCUPIED'
    assert visual_slot_occupancy(polygon,[[400,100,500,300]],(480,640,3))=='VISUALLY_CLEAR'
    assert visual_slot_occupancy([[-5,100],[300,100],[300,300],[-5,300]],[],(480,640,3))=='UNKNOWN'
