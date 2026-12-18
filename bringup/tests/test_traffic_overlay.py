"""Pixel-space overlays retain input, class identity and invalid-value checks."""
import numpy as np
import pytest
from morai_camera.traffic_overlay import NAMES,draw_detections


def test_all_six_labels_draw_without_mutating_camera_frame():
    frame=np.zeros((100,600,3),np.uint8)
    detections=[dict(class_id=i,confidence=.9,xyxy=[i*100,30,i*100+90,90])for i in range(6)]
    output=draw_detections(frame,detections)
    assert NAMES==('red','yellow','green','left_only','left_and_green','red_yellow')
    assert not frame.any()
    assert all(output[:,i*100:(i+1)*100].any()for i in range(6))

@pytest.mark.parametrize('item',[
    dict(class_id=6,confidence=.8,xyxy=[0,0,20,20]),
    dict(class_id=0,confidence=float('nan'),xyxy=[0,0,20,20]),
    dict(class_id=0,confidence=.8,xyxy=[20,0,10,20]),
    dict(class_id=0,confidence=.8,xyxy=[0,0,float('inf'),20])])
def test_invalid_detection_is_not_displayed_as_signal(item):
    with pytest.raises(ValueError):draw_detections(np.zeros((30,30,3),np.uint8),[item])
