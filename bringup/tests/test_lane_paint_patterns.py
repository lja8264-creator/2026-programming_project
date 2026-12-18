"""Crosswalk paint must not seed a pair of lane borders."""
import cv2
import numpy as np

from morai_camera.lane_core import LaneDetector


def crosswalk():
    image=np.zeros((480,640),np.uint8)
    for x in range(30,610,80):
        cv2.rectangle(image,(x,60),(x+24,320),255,-1)
    return image


def test_regular_crosswalk_bars_do_not_bootstrap_lane_pair():
    filtered=LaneDetector.filter_lane_components(crosswalk())
    assert not filtered.any()
    detector=LaneDetector()
    for _ in range(4):fits,_=detector.search(filtered)
    assert fits==[None,None]


def test_side_clipped_crosswalk_bars_are_removed_together():
    image=crosswalk();image[200:,:55]=0;image[220:,590:]=0
    assert not LaneDetector.filter_lane_components(image).any()


def test_continuous_lane_border_survives_crosswalk_band():
    image=crosswalk();cv2.line(image,(121,0),(121,479),255,8)
    filtered=LaneDetector.filter_lane_components(image)
    assert filtered[:,121].all()
    assert not filtered[150:280,350:375].any()


def test_parallel_dashed_lanes_are_too_widely_spaced_to_be_crosswalk():
    image=np.zeros((480,640),np.uint8)
    for x in (60,220,380,540):cv2.rectangle(image,(x,60),(x+8,320),255,-1)
    assert np.array_equal(LaneDetector.filter_lane_components(image),image)


def test_two_actual_lane_markings_are_preserved():
    image=np.zeros((480,640),np.uint8)
    for x in (170,450):cv2.rectangle(image,(x,30),(x+12,450),255,-1)
    assert np.array_equal(LaneDetector.filter_lane_components(image),image)


def test_small_bright_fragments_are_removed_without_losing_dashed_lane():
    image=np.zeros((480,640),np.uint8)
    for y in (20,140,260,380):cv2.rectangle(image,(170,y),(182,y+60),255,-1)
    cv2.rectangle(image,(500,180),(509,203),255,-1)
    cv2.fillPoly(image,[np.array([(300,479),(307,449),(314,479)])],255)
    filtered=LaneDetector.filter_lane_components(image)
    assert np.array_equal(filtered[:,170:183],image[:,170:183])
    assert not filtered[:,490:520].any()
    assert not filtered[:,290:320].any()


def test_cropped_arrow_tip_is_not_constant_width_lane_paint():
    image=np.zeros((480,640),np.uint8)
    cv2.fillPoly(image,[np.array([(310,380),(295,479),(325,479)])],255)
    assert not LaneDetector.filter_lane_components(image).any()


def test_short_zigzag_paint_is_rejected_but_slanted_dash_is_kept():
    image=np.zeros((480,640),np.uint8)
    cv2.polylines(image,[np.array([(500,150),(480,180),(510,180),(490,210)])],False,255,10)
    cv2.line(image,(170,150),(185,220),255,8)
    filtered=LaneDetector.filter_lane_components(image)
    assert not filtered[:,460:530].any()
    assert filtered[:,160:200].any()
