#!/usr/bin/env python3
"""MORAI UDP 카메라 수신 + OpenCV 버드아이뷰 / 슬라이딩 윈도우 곡선 차선 검출.

실행: python3 linedetect_opencv.py
MORAI 카메라: RGB / GT None / UDP / Destination IP 127.0.0.1 / Port 9092
현재 MORAI Host Port는 9091이며 수신 포트와 달라야 한다.
서로 다른 PC라면 Destination IP를 이 프로그램을 실행하는 PC의 IP로 설정.
타임스탬프가 있는 MORAI 23.R1 이후 패킷 형식을 사용한다.
차량 제어용이 아닌 영상 확인 및 차선 검출 학습용 예제이다.
"""

import argparse
import socket
import struct
import time

import cv2
import numpy as np
from morai_common.udp_timing import sensor_timestamp_ns
from .lane_roi import validate_polygon

# 영상 아래쪽 40%만 색상 추출과 버드아이뷰 입력으로 사용한다.
ROAD_HEIGHT_RATIO = 0.40
# ===== 아래쪽 영역 내부의 사다리꼴 폭/중심 조절 (%) =====
ROI_DEFAULTS = {
    "Top width": 60,      # 사용자 지정 ROI 고정값
    "Bottom width": 140,  # 화면 밖으로 연장된 차선까지 포함 가능
    "Top center": 50,
    "Bottom center": 50,
}
# ROI와 별개인 카메라 원근 보정점. 직선 구간 실측 x / 영상 너비(639).
# 순서: 위 왼쪽, 위 오른쪽, 아래 오른쪽, 아래 왼쪽. 화면 밖 좌표도 유효.
BEV_CALIBRATION_X = np.array([265.2736, 480.8550, 942.4093, -35.1243]) / 639.0
WHITE_MIN_VALUE = 95  # 일반 조명에서 적용하는 흰색 밝기 하한
CENTER_HOLD_SECONDS = 0.30
LANE_WIDTH_MAX_AGE_SECONDS = 1.0


class CameraReceiver:
    """MOR + timestamp(8) + index(4) + size(4) + JPEG 조각 + AI/EI."""

    def __init__(self):
        self.frame_id = None
        self.parts = {}
        self.last_index = None
        self.decoded_stamp_ns=None

    def feed(self, packet, decode=True):
        if len(packet) < 21 or packet[:3] != b"MOR":
            return None
        if packet[-2:] not in (b"AI", b"EI"):
            return None
        index, size = struct.unpack_from("<II", packet, 11)
        if index > 255 or not 0 < size <= len(packet) - 21:
            return None
        frame_id = packet[3:11]
        if frame_id != self.frame_id:
            self.frame_id = frame_id
            self.parts = {}
            self.last_index = None
        # 고정 길이 패킷의 뒤쪽 0 패딩은 Size를 이용해 제외한다.
        self.parts[index] = packet[19:19 + size]
        if packet[-2:] == b"EI":
            self.last_index = index
        if self.last_index is None:
            return None
        if not all(i in self.parts for i in range(self.last_index + 1)):
            return None
        jpeg = b"".join(self.parts[i] for i in range(self.last_index + 1))
        self.parts = {}
        self.last_index = None
        if not decode:
            return None
        if not jpeg.startswith(b"\xff\xd8"):
            return None
        image=cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        try:self.decoded_stamp_ns=sensor_timestamp_ns(frame_id)
        except ValueError:self.decoded_stamp_ns=None
        return image


class LaneDetector:
    """색상 마스크 → 원근 변환 → 슬라이딩 윈도우 → 강건한 2차 피팅.

    projection을 지정하면 센서 내부/외부 파라미터로 ROI와 BEV를 계산한다.
    지정하지 않은 기존 호출은 ROAD_HEIGHT_RATIO와 BEV_CALIBRATION_X를 사용한다.
    색상과 좌우 위치는 별개: 노란색/흰색 모두 어느 쪽에서도 검출한다.
    """

    def __init__(self, controls=False, projection=None, roi_trapezoid=None, smooth_masks=False,
                 roi_polygon=None):
        self.controls = controls
        self.projection = projection
        self.smooth_masks = smooth_masks
        # Normalized input-image top/bottom y and top/bottom widths. This is
        # a detection mask; it must not change the calibrated BEV homography.
        self.roi_trapezoid = None
        if roi_trapezoid is not None:
            top, bottom, top_width, bottom_width = map(float, roi_trapezoid)
            if (not np.isfinite([top, bottom, top_width, bottom_width]).all()
                    or not (0 <= top < bottom <= 1 and 0 < top_width <= 1 and 0 < bottom_width <= 1)):
                raise ValueError('Invalid lane ROI trapezoid ratios')
            self.roi_trapezoid = (top, bottom, top_width, bottom_width)
        self.last_roi_polygon = None
        self.roi_polygon = None if roi_polygon is None else validate_polygon(roi_polygon)
        self.min_lane_width_ratio = .22 if projection is not None else .35
        self.last_bev = None
        self.previous = [None, None]
        self.missed = [0, 0]
        self.pending = [None, None]
        self.confirmations = [0, 0]
        self.lane_width = None
        self.center = None
        self.center_seen_at = None
        self.width_curve = None
        self.normal_lane_width = None
        self.width_seen_at = None
        self.invalid_pair = False
        self.geometry = None
        if controls:
            cv2.namedWindow("Bird Eye + Sliding Windows", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Bird Eye + Sliding Windows", 1280, 560)

    @staticmethod
    def color_masks(frame, roi=None):
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV)
        sample = np.ones(frame.shape[:2], dtype=bool) if roi is None else roi > 0
        if not sample.any():
            return np.zeros(frame.shape[:2], np.uint8), np.zeros(frame.shape[:2], np.uint8)
        # 터널 노면은 푸른 조명 때문에 채도가 높다. 저채도 픽셀만으로
        # 노면 밝기를 추정하면 밝은 차선/벽만 남아 임계값이 과도하게 높아진다.
        # ROI 안의 전체 노면으로 저조도를 판단하고, 일반 조명 기준은 유지한다.
        road_value = float(np.percentile(hsv[:, :, 2][sample], 40))
        if road_value < 65:
            contrast = max(12., min(30., road_value * .5))
            white_value = int(np.clip(road_value + contrast, 25, WHITE_MIN_VALUE))
            yellow_value = int(np.clip(road_value + 12, 20, 85))
            white_saturation = 85
        else:
            neutral = hsv[:, :, 2][sample & (hsv[:, :, 1] <= 65)]
            neutral_value = float(np.percentile(neutral, 40)) if neutral.size else road_value
            white_value = int(np.clip(neutral_value + 30, WHITE_MIN_VALUE, 220))
            yellow_value, white_saturation = 85, 65
        white = cv2.inRange(hsv, (0, 0, white_value), (179, white_saturation, 255))
        yellow = cv2.inRange(hsv, (12, 65, yellow_value), (42, 255, 255))
        # 보닛/넓은 밝은 노면은 차선이 아니다. 가로로 넓게 이어진 면을 제거한다.
        broad_kernel = np.ones((1, max(31, frame.shape[1] // 8)), np.uint8)
        broad = cv2.morphologyEx(white, cv2.MORPH_OPEN, broad_kernel)
        white = cv2.bitwise_and(white, cv2.bitwise_not(broad))
        kernel = np.ones((3, 3), np.uint8)
        # Median filtering removes isolated dots without joining distant markings.
        return tuple(cv2.morphologyEx(cv2.medianBlur(mask, 3), cv2.MORPH_CLOSE,
                                      kernel) for mask in (white, yellow))

    @staticmethod
    def filter_lane_components(binary):
        """BEV에서 도색의 행별 폭으로 화살표 머리/가로 도색을 제거한다.

        곡선은 전체 바운딩 박스가 넓어도 각 행에서는 좁으므로 유지한다.
        화살표의 가는 몸통만 남지 않도록 연결된 도색 전체를 제외한다.
        """
        h, w = binary.shape
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        keep = np.zeros(count, np.uint8)
        candidates = []
        for label in range(1, count):
            x, y, width, height, area = stats[label]
            if area < max(15, h * w // 10000):
                continue
            component = labels[y:y + height, x:x + width] == label
            rows = component.any(axis=1)
            pixels = component[rows]
            widths = (width - np.argmax(pixels[:, ::-1], axis=1)
                      - np.argmax(pixels, axis=1))
            typical = float(np.median(widths))
            # 가로 도색이나 매우 넓은 면은 세로 차선 후보에서 제외한다.
            if (typical > max(40, w * .10)
                    or len(widths) < max(typical * 1.5, h * .08)):
                continue
            # A cropped arrow tip can look like a short vertical marking.
            # Its paint width grows from a point; ordinary lane paint stays
            # approximately constant in the calibrated ground view.
            end = max(3, len(widths)//5)
            ends = [float(np.median(widths[:end])), float(np.median(widths[-end:]))]
            if len(widths) < h*.25 and min(ends) < .35*max(ends):
                continue
            if len(widths) < h*.25:
                yy = np.flatnonzero(rows).astype(float)
                left_edge = np.argmax(pixels, axis=1)
                right_edge = width-1-np.argmax(pixels[:, ::-1], axis=1)
                centers = (left_edge+right_edge)/2
                fit = np.polyfit(yy/max(1, height-1), centers, 2)
                residual = np.abs(centers-np.polyval(fit, yy/max(1, height-1)))
                if np.percentile(residual, 90) > max(3., typical*.2):
                    continue
            # 머리는 몸통에 비해 여러 행에서 넓다. 최대 폭 하나만 쓰면
            # 안티앨리어싱/작은 잡음에도 정상 차선이 제거되므로 비율을 센다.
            wide_rows = np.count_nonzero(widths > max(typical * 2.2, typical + 10))
            if wide_rows >= max(3, len(widths) * .07):
                continue
            keep[label] = 255
            candidates.append((label, x+width/2, y, y+height, typical, height))
        # A crosswalk has several similarly sized, closely spaced bars that
        # end in the same forward band. They are paint, but not lane borders.
        # Long continuous borders and widely separated dashed lanes are kept.
        for anchor in candidates:
            if not h*.25 <= anchor[5] <= h*.85:
                continue
            group = [v for v in candidates if h*.25 <= v[5] <= h*.85
                     and abs(v[2]-anchor[2]) <= h*.10 and abs(v[3]-anchor[3]) <= h*.06
                     and .6*anchor[4] <= v[4] <= 1.6*anchor[4]]
            if len(group) < 4:
                continue
            centers = np.sort([v[1] for v in group]); gaps = np.diff(centers)
            spacing = float(np.median(np.sort(gaps)[:max(1, (len(gaps)+1)//2)]))
            paint_width = float(np.median([v[4] for v in group]))
            if (centers[-1]-centers[0] < w*.35 or not 1.5*paint_width <= spacing <= 8*paint_width
                    or np.any(gaps/spacing > 3.25)
                    or np.any(np.abs(gaps/spacing-np.rint(gaps/spacing)) > .25)):
                continue
            top = min(v[2] for v in group); bottom = max(v[3] for v in group)
            height = float(np.median([v[5] for v in group]))
            for item in candidates:
                # Include bars clipped by the trapezoid's sides; never erase a
                # continuous border extending beyond this crosswalk band.
                offset = (item[1]-centers[0])/spacing
                if (top-h*.10 <= item[2] and item[3] <= bottom+h*.06
                        and .45*height <= item[5] <= h*.85
                        and .5*paint_width <= item[4] <= 1.8*paint_width
                        and abs(offset-round(offset)) <= .25):
                    keep[item[0]] = 0
        return keep[labels]

    @staticmethod
    def fit_curve(xs, ys, height):
        # One median x per row avoids giving thick paint excessive weight.
        rows = np.unique(ys)
        if len(rows) < 30 or np.ptp(rows) < height * 0.25:
            return None
        centers = np.array([np.median(xs[ys == y]) for y in rows])
        t = rows / (height - 1)
        good = np.ones(len(rows), dtype=bool)
        for _ in range(4):
            if good.sum() < 25 or np.ptp(rows[good]) < height * 0.25:
                return None
            coef = np.polyfit(t[good], centers[good], 2)
            residual = np.abs(centers - np.polyval(coef, t))
            limit = max(5.0, 2.5 * np.median(residual[good]))
            good = residual <= limit
        if good.sum() < 25 or np.ptp(rows[good]) < height * 0.25:
            return None
        coef = np.polyfit(t[good], centers[good], 2)
        return coef, int(rows[good].min()), int(rows[good].max())

    @staticmethod
    def window_bounds(centers, active, width, margin):
        """행별 실제 탐색 범위. 좌우는 같은 픽셀을 포함하지 않는다."""
        centers = np.asarray(centers, dtype=float)
        radii = np.full_like(centers, float(margin))
        both = all(active)
        if both:
            gap = centers[1] - centers[0]
            radii[:] = np.minimum(margin, np.maximum(0, gap * .45))
        lower = np.ceil(centers - radii).astype(int)
        upper = np.floor(centers + radii).astype(int)
        if both:
            middle = np.floor((centers[0] + centers[1]) / 2).astype(int)
            upper[0] = np.minimum(upper[0], middle)
            lower[1] = np.maximum(lower[1], middle + 1)
            # 교차하거나 같은 선으로 모이는 행은 탐색하지 않는다.
            invalid = gap < 4
            lower[:, invalid] = 1
            upper[:, invalid] = 0
        lower = np.maximum(lower, 0)
        upper = np.minimum(upper, width - 1)
        for side in range(2):
            if not active[side]:
                lower[side] = 1
                upper[side] = 0
        return lower, upper

    @staticmethod
    def display_windows(lower, upper, margin):
        """가까운 좌우 탐색 창은 외곽선 하나로 표시한다. 탐색 경계는 유지한다."""
        valid = lower <= upper
        merged = (valid[0] & valid[1]
                  & (lower[1] - upper[0] <= max(4, margin * .25)))
        return [(lower[0], upper[1], merged),
                (lower[0], upper[0], valid[0] & ~merged),
                (lower[1], upper[1], valid[1] & ~merged)]

    def search(self, binary):
        h, w = binary.shape
        histogram = np.sum(binary[h // 2:] > 0, axis=0).astype(np.float32)
        histogram = np.convolve(histogram, np.ones(15) / 15, mode="same")
        mid = w // 2
        # 점선/교차로로 아래쪽 차선이 비었으면 멀리 보이는 픽셀에서 시작점 탐색.
        full_histogram = np.convolve(np.sum(binary > 0, axis=0),
                                     np.ones(15) / 15, mode="same")
        for low, high in ((0, mid), (mid, w)):
            if histogram[low:high].max() < 5:
                histogram[low:high] = full_histogram[low:high]
        starts = [int(np.argmax(histogram[:mid])),
                  int(np.argmax(histogram[mid:])) + mid]
        if self.projection is not None:
            # Wide bright curbs in adjacent lanes can dominate the histogram.
            # Acquire the nearest supported marking on each side of the car.
            for side, (low, high) in enumerate(((0, mid), (mid, w))):
                supported = np.flatnonzero(histogram[low:high] >= max(5, histogram[low:high].max() * .25))
                bands = np.split(supported, np.flatnonzero(np.diff(supported) > 1) + 1)
                bands = [band for band in bands if len(band) >= 3]
                if bands:
                    band = bands[-1] if side == 0 else bands[0]
                    starts[side] = low + int(band[np.argmax(histogram[low + band])])
        ys, xs = binary.nonzero()
        debug = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        margin = max(25, int(w * 0.075))
        fits = []
        # 좌우 탐색 픽셀을 중복 할당하지 않는다.
        centers = starts[:]
        collected = [[], []]
        active = [self.previous[side] is not None or histogram[x] >= 5
                  for side, x in enumerate(starts)]
        for level in range(10):
            low = h - (level + 1) * h // 10
            high = h - level * h // 10
            rows = np.arange(low, high)
            predicted = np.stack([np.full(len(rows), centers[side], dtype=float)
                                  if self.previous[side] is None else
                                  np.polyval(self.previous[side], rows / (h - 1))
                                  for side in range(2)])
            lower, upper = self.window_bounds(predicted, active, w, margin)
            # 가까운 창은 내부 경계선 없이 하나의 외곽선으로 표시한다.
            for display_low, display_high, valid in self.display_windows(lower, upper, margin):
                valid_rows = np.flatnonzero(valid)
                groups = np.split(valid_rows, np.flatnonzero(np.diff(valid_rows) > 1) + 1)
                for group in groups:
                    if not len(group):
                        continue
                    outline = np.vstack((np.column_stack((display_low[group], rows[group])),
                                         np.column_stack((display_high[group[::-1]], rows[group[::-1]]))))
                    cv2.polylines(debug, [outline.astype(np.int32)], True, (0, 200, 0), 1)
            level_inds = np.flatnonzero((ys >= low) & (ys < high))
            row_inds = ys[level_inds] - low
            for side in range(2):
                if not active[side]:
                    continue
                mask = ((xs[level_inds] >= lower[side, row_inds])
                        & (xs[level_inds] <= upper[side, row_inds]))
                inds = level_inds[mask]
                collected[side].extend(inds.tolist())
                if len(inds) >= 15:
                    centers[side] = int(np.median(xs[inds]))
        for side in range(2):
            inds = np.array(collected[side], dtype=int)
            fits.append(self.fit_curve(xs[inds], ys[inds], h))
        fits = self.validate_fits(fits, h, w)
        for side, fit in enumerate(fits):
            if fit is not None:
                inds = np.array(collected[side], dtype=int)
                debug[ys[inds], xs[inds]] = (90, 90, 255) if side == 0 else (255, 170, 40)
        return fits, debug

    def validate_fits(self, fits, h, w):
        """연속 프레임/좌우 기하를 확인한 현재 검출만 반환한다."""
        fits = list(fits)
        self.invalid_pair = False
        # 이전 차선에서 갑자기 이동한 도색은 새로운 차선으로 채택하지 않는다.
        for side, fit in enumerate(fits):
            old = self.previous[side]
            if fit is not None and old is not None:
                coef, lo, hi = fit
                t = np.linspace(lo, hi, 20) / (h - 1)
                if np.max(np.abs(np.polyval(coef - old, t))) > w * .06:
                    fits[side] = None
        measured_width = None
        if all(f is not None for f in fits):
            lo = max(fits[0][1], fits[1][1]); hi = min(fits[0][2], fits[1][2])
            valid = hi - lo >= h * .20
            if valid:
                t = np.linspace(lo, hi, 20) / (h - 1)
                separation = np.polyval(fits[1][0], t) - np.polyval(fits[0][0], t)
                measured_width = float(np.median(separation))
                # BEV 보정의 기준 폭은 화면의 약 60%. 교차/급격한 벌어짐을 제외한다.
                valid = (np.all((separation >= w * self.min_lane_width_ratio) & (separation <= w * .85))
                         and np.ptp(separation) <= w * .16)
                if self.lane_width is not None:
                    valid = valid and abs(measured_width - self.lane_width) <= w * .08
            if not valid:
                self.invalid_pair = True
                fits = [None, None]
                measured_width = None
        # 최초 획득은 좌우 쌍으로 확인한다. 머리가 잘린 단독 화살표 몸통을
        # 처음부터 차선으로 확정하지 않는다. 추적 중에는 한쪽 차선도 유지 가능.
        if all(old is None for old in self.previous) and any(f is None for f in fits):
            fits = [None, None]
        for side, fit in enumerate(fits):
            if fit is None:
                self.pending[side] = None
                self.confirmations[side] = 0
                self.missed[side] += 1
                if self.missed[side] >= 5:
                    self.previous[side] = None
                # 이전 값은 잠깐 탐색에만 쓰고 현재 화면에는 그리지 않는다.
                continue
            coef, lo, hi = fit
            old = self.previous[side]
            if old is None:
                pending = self.pending[side]
                t = np.linspace(lo, hi, 20) / (h - 1)
                stable = pending is not None and np.max(np.abs(np.polyval(coef - pending, t))) <= w * .04
                self.confirmations[side] = self.confirmations[side] + 1 if stable else 1
                self.pending[side] = coef
                if self.confirmations[side] < 3:
                    fits[side] = None
                    continue
            if old is not None:
                coef = 0.65 * old + 0.35 * coef
            self.previous[side] = coef
            self.missed[side] = 0
            fits[side] = (coef, lo, hi)
        if all(f is not None for f in fits) and measured_width is not None:
            self.lane_width = measured_width if self.lane_width is None else .8 * self.lane_width + .2 * measured_width
        if all(old is None for old in self.previous):
            self.lane_width = None
        return fits

    @staticmethod
    def normal_offset(fit, distance, h, w):
        """BEV 픽셀 좌표에서 차선의 단위 법선을 따라 평행 곡선을 만든다.

        양수 거리는 오른쪽, 음수는 왼쪽. 화면 밖/접힌 곡선은 그리지 않는다.
        """
        coef, lo, hi = fit
        yy = np.linspace(lo, hi, max(64, int(hi - lo + 1)))
        t = yy / (h - 1)
        xx = np.polyval(coef, t)
        slope = np.polyval(np.polyder(coef), t) / (h - 1)
        length = np.sqrt(1 + slope * slope)
        shifted_x = xx + distance / length
        shifted_y = yy - distance * slope / length
        # 급한 곡률로 평행 곡선이 접히면 x=f(y)로 표현할 수 없다.
        if np.any(np.diff(shifted_y) <= 0):
            return None
        keep = ((shifted_x >= 0) & (shifted_x < w)
                & (shifted_y >= 0) & (shifted_y <= h - 1))
        if keep.sum() < 30 or np.ptp(shifted_y[keep]) < h * .20:
            return None
        shifted_x, shifted_y = shifted_x[keep], shifted_y[keep]
        result = np.polyfit(shifted_y / (h - 1), shifted_x, 2)
        # 2차 곡선으로 재표현할 수 없는 급격한 굴곡은 확정하지 않는다.
        if np.max(np.abs(np.polyval(result, shifted_y / (h - 1)) - shifted_x)) > 3:
            return None
        return result, int(np.ceil(shifted_y.min())), int(np.floor(shifted_y.max()))

    def update_center(self, fits, h, w, now=None):
        """현재 중앙선, 한쪽 차선 추정, 짧은 유지 중 하나를 반환한다.

        유지 자체는 관측 시각을 갱신하지 않으므로 누락이 길어지면 만료된다.
        """
        now = time.monotonic() if now is None else now
        if self.invalid_pair:
            self.center = None
            self.width_curve = None
            self.normal_lane_width = None
            return None, 'not found'
        candidate = None
        status = 'not found'
        width = None
        if all(fit is not None for fit in fits):
            left, right = fits
            lo, hi = max(left[1], right[1]), min(left[2], right[2])
            if hi > lo:
                width = right[0] - left[0]
                t = np.linspace(lo, hi, 20) / (h - 1)
                separation = np.polyval(width, t)
                if (np.all((separation >= w * self.min_lane_width_ratio) & (separation <= w * .85))
                        and np.ptp(separation) <= w * .16):
                    candidate = ((left[0] + right[0]) / 2, lo, hi)
                    status = 'detected'
                else:
                    self.center = None
                    self.width_curve = None
                    self.normal_lane_width = None
                    return None, 'not found'
        elif (self.normal_lane_width is not None and self.width_seen_at is not None
              and now - self.width_seen_at <= LANE_WIDTH_MAX_AGE_SECONDS):
            for side, fit in enumerate(fits):
                if fit is not None:
                    distance = (0.5 if side == 0 else -0.5) * self.normal_lane_width
                    candidate = self.normal_offset(fit, distance, h, w)
                    status = 'estimated' if candidate is not None else 'not found'
                    break
        if candidate is not None:
            coef, lo, hi = candidate
            t = np.linspace(lo, hi, 20) / (h - 1)
            xx = np.polyval(coef, t)
            if np.any((xx < 0) | (xx >= w)):
                self.center = None
                return None, 'not found'
            old = self.center
            if old is not None and now - self.center_seen_at <= CENTER_HOLD_SECONDS:
                overlap_lo, overlap_hi = max(lo, old[1]), min(hi, old[2])
                if overlap_hi > overlap_lo:
                    overlap = np.linspace(overlap_lo, overlap_hi, 20) / (h - 1)
                    if np.max(np.abs(np.polyval(coef - old[0], overlap))) > w * .08:
                        self.center = None
                        self.width_curve = None
                        self.normal_lane_width = None
                        return None, 'not found'
                    coef = .65 * old[0] + .35 * coef
            self.center = (coef, lo, hi)
            self.center_seen_at = now
            if width is not None:
                self.width_curve = width.copy()
                # 같은 y에서 측정한 가로 폭을 중앙 곡선의 법선 폭으로 환산한다.
                # 양쪽 검출이 확정된 구간의 중앙값을 사용해 일정 거리를 유지한다.
                measured_center = (fits[0][0] + fits[1][0]) / 2
                slope = np.polyval(np.polyder(measured_center), t) / (h - 1)
                self.normal_lane_width = float(np.median(np.polyval(width, t) / np.sqrt(1 + slope * slope)))
                self.width_seen_at = now
            return self.center, status
        if self.center is not None and now - self.center_seen_at <= CENTER_HOLD_SECONDS:
            return self.center, 'held'
        self.center = None
        return None, 'not found'

    @staticmethod
    def curve_points(fit, h, w):
        coef, lo, hi = fit
        yy = np.arange(lo, hi + 1)
        xx = np.polyval(coef, yy / (h - 1))
        keep = (xx >= 0) & (xx < w)
        return np.column_stack((xx[keep], yy[keep])).astype(np.int32)

    def process(self, frame, *, detect=True):
        h, w = frame.shape[:2]
        settings = ROI_DEFAULTS.copy()
        crop_height = max(2, min(h, int(round(h * ROAD_HEIGHT_RATIO))))
        crop_top = h - crop_height
        top_width, bottom_width = settings["Top width"]/100, settings["Bottom width"]/100
        top_center = settings["Top center"]/100
        bottom_center = settings["Bottom center"]/100
        geometry = (h, w, crop_top, *settings.values(), self.roi_trapezoid,
                    None if self.roi_polygon is None else tuple(self.roi_polygon.ravel()))
        if geometry != self.geometry:
            self.previous = [None, None]
            self.missed = [0, 0]
            self.pending = [None, None]
            self.confirmations = [0, 0]
            self.lane_width = None
            self.center = None
            self.center_seen_at = None
            self.width_curve = None
            self.normal_lane_width = None
            self.width_seen_at = None
            self.invalid_pair = False
            self.geometry = geometry
        src = np.float32([[(top_center-top_width/2)*(w-1), crop_top],
                          [(top_center+top_width/2)*(w-1), crop_top],
                          [(bottom_center+bottom_width/2)*(w-1), h-1],
                          [(bottom_center-bottom_width/2)*(w-1), h-1]])
        dst = np.float32([[w*0.20, 0], [w*0.80, 0],
                          [w*0.80, h-1], [w*0.20, h-1]])
        # ROI 모양을 무조건 직사각형으로 펴지 않고, 독립된 카메라 보정 사용.
        calibration_src = np.column_stack((BEV_CALIBRATION_X * (w-1),
                                            [crop_top, crop_top, h-1, h-1])).astype(np.float32)
        matrix = cv2.getPerspectiveTransform(calibration_src, dst)
        inverse = cv2.getPerspectiveTransform(dst, calibration_src)
        if self.projection is not None:
            self.projection.prepare(h, w)
            src = self.projection.source
            matrix, inverse = self.projection.matrix, self.projection.inverse
            crop_top = self.projection.crop_top
        roi = np.zeros((h, w), np.uint8)
        # 기존 모드에서는 사용자 사다리꼴, 보정 모드에서는 투영된 지면 영역.
        cv2.fillPoly(roi, [src.astype(np.int32)], 255)
        if self.projection is not None:
            roi = self.projection.roi
        if self.roi_trapezoid is not None:
            top, bottom, top_width, bottom_width = self.roi_trapezoid
            src = np.float32([[(.5-top_width/2)*(w-1), top*(h-1)],
                              [(.5+top_width/2)*(w-1), top*(h-1)],
                              [(.5+bottom_width/2)*(w-1), bottom*(h-1)],
                              [(.5-bottom_width/2)*(w-1), bottom*(h-1)]])
            roi = np.zeros((h, w), np.uint8)
            cv2.fillPoly(roi, [np.rint(src).astype(np.int32)], 255)
            crop_top = int(np.flatnonzero(roi.any(axis=1))[0])
        if self.roi_polygon is not None:
            src = (self.roi_polygon * [w-1, h-1]).astype(np.float32)
            roi = np.zeros((h, w), np.uint8)
            cv2.fillPoly(roi, [np.rint(src).astype(np.int32)], 255)
            crop_top = int(np.flatnonzero(roi.any(axis=1))[0])
        self.last_roi_polygon = src.copy()
        # 상단뿐 아니라 사다리꼴 바깥의 밝은 터널 벽도 밝기 추정에서 제외한다.
        cropped_masks = self.color_masks(frame[crop_top:, :], roi[crop_top:, :])
        white, yellow = [np.pad(mask, ((crop_top, 0), (0, 0)))
                         for mask in cropped_masks]
        warped = [cv2.warpPerspective(cv2.bitwise_and(mask, roi), matrix, (w, h),
                    flags=cv2.INTER_LINEAR if self.smooth_masks else cv2.INTER_NEAREST)
                  for mask in (white, yellow)]
        if self.smooth_masks:
            # Interpolate mask edges before binarization, rather than enlarging
            # each source pixel into a jagged block in the ground view.
            warped = [cv2.threshold(cv2.medianBlur(mask, 3), 127, 255, cv2.THRESH_BINARY)[1]
                      for mask in warped]
        binary = cv2.bitwise_or(*warped)
        binary = self.filter_lane_components(binary)
        bird = np.zeros_like(frame)
        bird[(warped[0] > 0) & (binary > 0)] = (255, 255, 255)
        bird[(warped[1] > 0) & (binary > 0)] = (0, 255, 255)
        self.last_bev = cv2.warpPerspective(frame, matrix, (w, h))
        if detect:
            fits, debug = self.search(binary)
        else:
            fits = [None, None]
            debug = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
        overlay = np.zeros_like(frame)
        for side, fit in enumerate(fits):
            if fit is None:
                continue
            pts = self.curve_points(fit, h, w)
            if len(pts) > 1:
                color = (90, 90, 255) if side == 0 else (255, 170, 40)
                cv2.polylines(debug, [pts], False, color, 4)
                cv2.polylines(overlay, [pts], False, color, 6)
        center, center_status = self.update_center(fits, h, w)
        self.last_fits = fits
        self.last_center_status = center_status
        if center is not None:
            center_pts = self.curve_points(center, h, w)
            if len(center_pts) > 1:
                for target in (bird, debug, overlay):
                    cv2.polylines(target, [center_pts], False,
                                  (0, 255, 0), 3, cv2.LINE_AA)
        projected = cv2.warpPerspective(overlay, inverse, (w, h))
        self.last_bev = cv2.addWeighted(self.last_bev, 1., overlay, .85, 0)
        projected = cv2.bitwise_and(projected, projected, mask=roi)
        result = cv2.addWeighted(frame, 1, projected, 0.85, 0)
        cv2.polylines(result, [src.astype(np.int32)], True, (0, 180, 0), 1)
        if self.roi_trapezoid is None and self.roi_polygon is None:
            cv2.line(result, (0, crop_top), (w-1, crop_top), (0, 255, 255), 1)
        roi_label = (f"Camera 1 BEV: {self.projection.near:g}-{self.projection.far:g}m"
                     if self.projection is not None else f"ROI: bottom {ROAD_HEIGHT_RATIO:.0%}")
        cv2.putText(result, roi_label,
                    (12, crop_top + 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 1)
        for side, fit in enumerate(fits):
            label = ("LEFT" if side == 0 else "RIGHT") + (": found" if fit else ": not found")
            cv2.putText(result, label, (12, 25 + side*26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2)
        cv2.putText(result, "CENTER: " + center_status,
                    (12, 77), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        # Callers that will not look at the debug panels this frame (camera5_node,
        # 2026-12-17) set debug_panels=False: the two full-size panels and their
        # hstack cost ~25 ms per 1080p frame. Default keeps the old behaviour.
        if not getattr(self, 'debug_panels', True):
            return result, None
        panels = []
        for title, picture in [("Bird Eye View: white / yellow", bird),
                               ("Sliding Windows: left red / right blue", debug)]:
            panel = cv2.copyMakeBorder(picture, 40, 0, 0, 0, cv2.BORDER_CONSTANT)
            cv2.putText(panel, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)
            panels.append(panel)
        return result, np.hstack(panels)


