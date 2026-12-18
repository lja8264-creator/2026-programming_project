"""Partial paint can become a bay only from independent, aligned evidence."""
import cv2
import numpy as np
import pytest
from morai_camera.parking_core import marking_candidates
from morai_camera.parking_temporal import TemporalPaintEvidence

SHAPE=(300,500)

def frame(index,top=True,closed=True):
    polygon=np.array([[160,70],[160,195],[223,195],[223,70]],float)
    polygon[:,1]-=index*5
    paint=np.zeros(SHAPE,np.uint8)
    cv2.line(paint,tuple(polygon[0].astype(int)),tuple(polygon[1].astype(int)),255,3)
    cv2.line(paint,tuple(polygon[2].astype(int)),tuple(polygon[3].astype(int)),255,3)
    cv2.line(paint,tuple(polygon[0].astype(int)),tuple(polygon[3].astype(int)),255,3)
    if closed:cv2.line(paint,tuple(polygon[1].astype(int)),tuple(polygon[2].astype(int)),255,3)
    visible=np.zeros(SHAPE,np.uint8)
    if top:visible[:145-index*5]=255
    else:visible[100-index*5:]=255
    return cv2.bitwise_and(paint,visible),visible,polygon


def accumulate(closed=True,motion_valid=True):
    bank=TemporalPaintEvidence();last=None
    for i in range(4):
        paint,visible,polygon=frame(i,top=i<2,closed=closed)
        transform=np.array([[1.,0.,0.],[0.,1.,-5.]]) if i and motion_valid else None
        output=bank.update(paint,visible,np.zeros(SHAPE,np.uint8),1+i*.2,transform)
        last=(paint,polygon,output)
    return bank,last


def verified(bank,paint,output):
    if output is None:return []
    return [bank.verify(c,paint) for c in marking_candidates(output[0],valid_mask=output[1])]


def test_two_cropped_views_recover_observed_closed_bay_without_extrapolation():
    for i in range(4):
        paint,visible,_=frame(i,top=i<2)
        assert not any(c['extent_complete'] and all(c['observed_edges']) for c in marking_candidates(paint,valid_mask=visible))
    bank,(paint,expected,output)=accumulate()
    result=[c for c in verified(bank,paint,output) if c['temporal_verified']]
    assert result and result[0]['coverage_fraction']>=.98
    assert result[0]['occupancy']=='VISUALLY_CLEAR'
    assert np.linalg.norm(result[0]['polygon_bev'].mean(0)-expected.mean(0))<4.
    assert result[0]['depth_m']<5.2


def test_two_parallel_sides_and_one_end_never_become_a_complete_temporal_bay():
    bank,(paint,_,output)=accumulate(closed=False)
    assert not any(c['temporal_verified'] for c in verified(bank,paint,output))


def test_missing_motion_resets_history_instead_of_joining_unrelated_views():
    bank,(paint,_,output)=accumulate(motion_valid=False)
    assert bank.frames==1
    assert not any(c['temporal_verified'] for c in verified(bank,paint,output))


def test_duplicate_frame_cannot_add_independent_evidence():
    bank=TemporalPaintEvidence();paint,visible,_=frame(0)
    bank.update(paint,visible,np.zeros(SHAPE,np.uint8),1.,None)
    for _ in range(5):assert bank.update(paint,visible,np.zeros(SHAPE,np.uint8),1.,np.array([[1.,0.,0.],[0.,1.,0.]])) is None
    assert bank.frames==1


def test_unobserved_interior_and_current_object_do_not_authorize_empty_slot():
    bank,(paint,polygon,output)=accumulate()
    raw=marking_candidates(output[0],valid_mask=output[1])[0]
    bank.coverage[110:130,180:200]=0
    assert bank.verify(raw,paint)['occupancy']=='UNKNOWN'
    bank.block_time[120,190]=bank.stamp-bank.started
    assert bank.verify(raw,paint)['occupancy']=='OCCUPIED'


def test_no_current_paint_cannot_renew_a_stored_rectangle():
    bank,(paint,_,output)=accumulate()
    for c in marking_candidates(output[0],valid_mask=output[1]):assert not bank.verify(c,np.zeros_like(paint))['temporal_verified']


def test_frame_gap_expires_the_accumulation_bank():
    bank,(paint,_,_)=accumulate();_,visible,_=frame(3,top=False)
    bank.update(paint,visible,np.zeros(SHAPE,np.uint8),4.,np.array([[1.,0.,0.],[0.,1.,-5.]]))
    assert bank.frames==1 and bank.status=='RESET_UNRELIABLE_MOTION'


@pytest.mark.parametrize('motion',[np.array([[2.,0.,0.],[0.,2.,0.]]),np.array([[1.,0.,100.],[0.,1.,0.]]),np.full((2,3),np.nan)])
def test_unreliable_transform_cannot_carry_old_boundaries(motion):
    bank,(paint,_,_)=accumulate();_,visible,_=frame(3,top=False)
    bank.update(paint,visible,np.zeros(SHAPE,np.uint8),1.8,motion)
    assert bank.frames==1


def test_stationary_crop_changes_do_not_count_as_independent_viewpoints():
    bank=TemporalPaintEvidence()
    for i in range(4):
        paint,visible,_=frame(0,top=i<2)
        output=bank.update(paint,visible,np.zeros(SHAPE,np.uint8),1+i*.2,None if i==0 else np.array([[1.,0.,0.],[0.,1.,0.]]))
    assert not any(c['temporal_verified'] for c in verified(bank,paint,output))


def test_neighbouring_small_bays_are_not_merged_into_one_large_slot():
    bank=TemporalPaintEvidence()
    for i in range(4):
        paint,visible,_=frame(i,top=i<2)
        paint[:]=0
        for x in (160,200,240):cv2.line(paint,(x,70-i*5),(x,195-i*5),255,3)
        cv2.line(paint,(160,70-i*5),(240,70-i*5),255,3)
        cv2.line(paint,(160,195-i*5),(240,195-i*5),255,3)
        paint=cv2.bitwise_and(paint,visible)
        output=bank.update(paint,visible,np.zeros(SHAPE,np.uint8),1+i*.2,None if i==0 else np.array([[1.,0.,0.],[0.,1.,-5.]]))
    result=verified(bank,paint,output)
    assert not any(c['temporal_verified'] and c['width_m']>2. for c in result)


def test_old_end_cap_expires_even_while_other_parts_remain_visible():
    bank,(paint,_,output)=accumulate();_,visible,_=frame(3,top=False)
    for i in range(1,24):output=bank.update(paint,visible,np.zeros(SHAPE,np.uint8),1.6+i*.2,np.array([[1.,0.,0.],[0.,1.,0.]]))
    assert not any(c['temporal_verified'] for c in verified(bank,paint,output))

