"""One map-centred passing maneuver for a stationary vehicle on the route."""
import math
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d

from morai_navigation.lattice_geometry import contact_transition_lengths
from .stopped_lead import StoppedLead
from morai_common.collision import collision_mask
from morai_navigation.speed_profile import route_speed_limit
from .connector import connector, crop_committed, tracking_margin
from .execution_prefix import checked_merge_prefix
from .geometry import Line, angle_delta, joined
from .merge_motion import APPROACH_TRACKING_TAIL_M, MergeMotionValidator
from .rear_yield import RearCorridorYield
from .merge_follow import merge_follow_target
from .accident_entry import AccidentEntryJob, entry_curvature_limit, entry_speed_limit


def smooth_lane(line, *, return_to_route=False):
    # MGeo link seams can have a tangent jump. Smooth the map samples before
    # applying a lateral offset, extrapolating both ends along their tangents.
    points = line.slice(0., line.length, .25)
    pad = np.arange(32, 0, -1)[:, None]
    extended = np.vstack((points[0] - pad*(points[1]-points[0]), points,
                          points[-1] + pad[::-1]*(points[-1]-points[-2])))
    # The global route can turn sharply beyond the actual return connector.
    # Keep the same geometric tolerance and reduce the smoothing span there.
    # A return reference is the line the car finally settles on: cutting a
    # route corner by sigma 8 (0.15 m) shows up as a lateral overshoot.
    tolerance = .08 if return_to_route else .25
    for sigma in ((8.,4.,2.,1.) if return_to_route else (8.,)):
        smooth = gaussian_filter1d(extended, sigma, axis=0)[32:-32]
        if np.max(np.linalg.norm(smooth[:, :2]-points[:, :2], axis=1)) <= tolerance:
            return Line(smooth)
    raise ValueError('AMBIGUOUS_LANE_CENTRELINE')


RETURN_OVERSHOOT_TOLERANCE_M = .03


def quintic_return_offset(lateral, heading_delta, length, samples=241):
    """Lateral offset of connector()'s quintic: start offset/slope, zero end state."""
    s = np.linspace(0., length, samples)
    u = s/length
    fade = 1-10*u**3+15*u**4-6*u**5
    return s, lateral*fade + math.tan(heading_delta)*length*(u-6*u**3+8*u**4-3*u**5)


def no_overshoot_length(lateral, heading_delta, nominal, curvature_limit):
    """Shorten a return whose heading already converges so it does not cross the route.

    A re-anchor in the middle of a return starts with the car already
    yawed toward the route. A long quintic then carries that slope past the
    centre line (e.g. -0.53 m, 10 deg, 22 m -> +0.35 m). Returns None when the
    nominal shape is already monotonic or no shorter shape fits the curvature.
    """
    if not (math.isfinite(lateral) and math.isfinite(heading_delta) and math.isfinite(nominal)):
        return None
    def overshoot(length):
        _, offset = quintic_return_offset(lateral, heading_delta, length)
        return float(np.max(-np.sign(lateral)*offset))
    if abs(lateral) < .05 or overshoot(nominal) <= RETURN_OVERSHOOT_TOLERANCE_M:
        return None
    for length in np.arange(nominal, 5.9, -.5):
        if overshoot(length) > RETURN_OVERSHOOT_TOLERANCE_M:
            continue
        s, offset = quintic_return_offset(lateral, heading_delta, length)
        if float(np.max(np.abs(np.gradient(np.gradient(offset, s), s)))) <= .5*curvature_limit:
            return float(length)
        return None
    return None


def adjacent_line(road_map, route_ids, road, point, heading):
    """Follow consecutive, physically connected neighbors on one side of this route."""
    ids = [key for key in route_ids if key in road_map.lines]
    if not ids:
        raise ValueError('NO_PHYSICAL_ROUTE_LANE')
    projections = [road_map.lines[key].project(point) for key in ids]
    eligible = [i for i, at in enumerate(projections)
                if abs(angle_delta(at.heading, heading)) < .45 and at.distance < 2.]
    if not eligible:
        raise ValueError('ACCIDENT_OUTSIDE_ROUTE_LANE')
    i = min(eligible, key=lambda j: projections[j].distance)
    for side in ('right', 'left'):
        adjacent = [road_map.rows[key].get(side + '_lane_change_dst_link_idx') for key in ids]
        target = adjacent[i]
        if target not in road.allowed_links or target not in road_map.lines:
            continue
        start = end = i
        def connected(a, b):
            first, second = adjacent[a], adjacent[b]
            if first not in road.allowed_links or second not in road.allowed_links:
                return False
            return (road_map.rows[first]['to_node_idx'] == road_map.rows[second]['from_node_idx']
                    and np.linalg.norm(road_map.lines[first].points[-1] -
                                       road_map.lines[second].points[0]) <= .75)
        while start and connected(start-1, start):
            start -= 1
        while end+1 < len(ids) and connected(end, end+1):
            end += 1
        return target, smooth_lane(joined([road_map.rows[key] for key in adjacent[start:end+1]]))
    raise ValueError('NO_PERMITTED_ADJACENT_LANE')


class AccidentLane:
    arrival_tolerance = .25
    wait_gap = 4.9
    # Start checking return as soon as ego's rear clears the occupied front.
    # The complete return curve and traffic gap still need independent approval.
    pass_clearance = 0.
    entry_gap = 1.4
    maneuver_speed = 32. / 3.6

    def __init__(self, base, reference, road_map, route_ids, rear_horizon=1.5, observe_s=0., executor=None):
        self.base = base
        self.motion = MergeMotionValidator(base)
        self.motion.enabled = True
        self.line = reference
        self.map = road_map
        self.route_ids = tuple(route_ids)
        self.observation = StoppedLead(observe_s) if observe_s else None
        self.rear_yield = RearCorridorYield(rear_horizon)
        self.generation = 0
        self.clock_ns = None
        self.entry_job = AccidentEntryJob(executor,list(road_map.rows.values()),route_ids)
        self.reset()

    def reset(self):
        self.entry_job.reset()
        self.blocker = self.target = self.target_id = self.path = None
        if self.observation:
            self.observation.reset()
        self.clear_stamp = None
        self.last_clear_stamp = None
        self.gone = False
        self.rear_yield.reset()
        self.passer_ids = set()
        self.passer_committed = False
        self.passer_follow = None
        self.motion.following = False
        self.motion.rear_yield_admission = False
        self.motion.committed_tracking = False
        self.missing_blocker_frames = 0
        self.unverified_ids = []
        self.enumeration_saturated = False
        self.anchor_center = None
        self.anchor = None
        self.replay_staging = False
        self.staging_valid = False
        self.next_staging_check = 0.
        self.staging_scan = None
        self.preview = None
        self.phase = 'NORMAL_DRIVING'
        self.reason = self.path_reason = None
        self.distance = None
        self.change_started = None
        self.return_line = None
        self.return_reason = None
        self.curve_trials = []
        self.departed = False
        self.safe_ns = self.approved_ns = None
        self.motion.accident_endpoint = None

    def detect(self, pose, vehicles):
        at = self.line.project(pose[:2], heading=pose[2], unique=True)
        if at.distance > 1. or self.line.length-at.station < 3.:
            return None
        horizon = min(self.line.length-at.station, max(40., pose[3]*8.))
        path = self.base.global_window(at.station, horizon)
        candidates = []
        for vehicle in vehicles:
            position = self.line.project(vehicle['center'][:2])
            if (not at.station < position.station <= at.station+horizon or position.distance > 2.
                    or abs(vehicle['center'][2]-position.height) > 2.5):
                continue
            if collision_mask(path['xy'], path['yaw'], [vehicle], self.base.cfg).any():
                candidates.append((position.station, vehicle))
        return min(candidates, key=lambda item: item[0])[1] if candidates else None

    @property
    def fsm_state(self):
        if self.phase == 'NORMAL_DRIVING':
            return 'FOLLOW'
        if self.observation and self.path is None and not self.observation.ready:
            return 'STOP_OBSERVE'
        if self.reason == 'CONFIRMING_SAFE_GAP':
            return 'AVOID_PREPARE'
        return {'APPROACH_ACCIDENT': 'AVOID_PREPARE', 'WAIT_FOR_GAP': 'YIELD_WAIT',
                'WAIT_FOR_LATTICE_RETURN': 'RETURN', 'RETURN_TO_GLOBAL_PATH': 'RETURN',
                'LANE_CHANGE': 'AVOID', 'PASS_ACCIDENT': 'AVOID'}[self.phase]

    def stable_gap(self, clear):
        if not self.observation:
            return clear
        stamp = self.observation.stamp
        if not clear or stamp is None:
            self.clear_stamp = self.last_clear_stamp = None
            return False
        if self.last_clear_stamp is None or not 0 <= stamp - self.last_clear_stamp <= 500_000_000:
            self.clear_stamp = stamp
        self.last_clear_stamp = stamp
        return True

    def extent(self):
        stations = [self.line.project(p).station for p in self.blocker['polygon']]
        return min(stations), max(stations)

    def stop_station(self):
        """Reference-point station for a 3 m longitudinal bumper gap.

        The blocker extent already includes its complete observed shape.
        front is measured from the ego localization reference, not its centre.
        Collision uncertainty is checked separately on the approach path.
        """
        return self.extent()[0] - self.base.cfg.front - self.wait_gap

    def curve(self, target, pose, horizon, minimum=None):
        at = target.project(pose[:2], unique=True)
        if minimum is None:
            # Peak normalized quintic lateral acceleration is 10/sqrt(3).
            # Bound both outbound and return curves (including initial yaw slope).
            curvature = .78 * min(self.base.cfg.max_curvature, self.base.cfg.route_curvature_limit)
            diff = abs(angle_delta(pose[2], at.heading))
            avail = max(16., target.length - at.station - 5.5)
            base_min = 22. if target is not self.target else 15.
            minimum = min(avail, max(base_min, math.sqrt((10./math.sqrt(3.))*abs(at.lateral)/curvature)
                                     + 3.2*diff/max(curvature, 1e-4)))
        duration = 3.5
        if target is not self.target:
            shortened = no_overshoot_length(at.lateral, angle_delta(pose[2], at.heading), minimum,
                                            .78 * min(self.base.cfg.max_curvature, self.base.cfg.route_curvature_limit))
            if shortened is not None:
                minimum, duration = shortened, 0.
        path = connector(target, pose, target.length-at.station, step=self.base.cfg.step,
                         duration_s=duration, horizon_m=horizon, minimum_length_m=minimum,
                         allow_aligned=target is not self.target, max_heading_rad=.65)
        path['accident_endpoint'] = target.at(min(target.length, at.station + path['transition_m']))[:2]
        return path

    def entry_curve(self, pose, horizon, static):
        static = [o for o in static if o['id'] != self.blocker['id']] + [self.blocker]
        curv_limit = entry_curvature_limit(self.base.cfg)
        path = self.curve(self.target, pose, horizon)
        valid, reason = self.base.validate(path, pose, static, curvature_limit_m_inv=curv_limit)
        self.curve_trials = [dict(transition_m=path['transition_m'], valid=valid, reason=reason)]
        if valid or reason != 'FULL_BODY_COLLISION':
            return path, valid
        station = self.line.project(pose[:2]).station
        center = self.base.global_window(station, min(horizon, self.line.length - station))
        hits = np.flatnonzero(collision_mask(center['xy'], center['yaw'], [self.blocker], self.base.cfg))
        if not len(hits):
            return path, valid
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(center['xy'], axis=0), axis=1))]
        contact = float(arc[hits[0]])
        path['center_first_collision_distance_m'] = contact
        delta = self.target.project(pose[:2]).lateral
        lengths = set(contact_transition_lengths(delta, contact, path['transition_m'], curv_limit))
        # The analytic bound is sufficient, not necessary. Test shorter
        # shapes against actual sampled world curvature and full occupancy.
        nominal = path['transition_m']
        lengths.update(nominal * ratio for ratio in (.9, .8, .7, .6, .5, .45, .4, .35))
        for length in sorted(lengths, reverse=True):
            if length < max(6.5, pose[3] * 1.8):
                continue
            trial = self.curve(self.target, pose, horizon, minimum=length)
            valid, reason = self.base.validate(trial, pose, static, curvature_limit_m_inv=curv_limit)
            self.curve_trials.append(dict(transition_m=trial['transition_m'], valid=valid, reason=reason))
            if valid:
                trial['center_first_collision_distance_m'] = contact
                return trial, True
        return path, False

    def can_check_entry(self, remaining, speed):
        # Evaluate the actual lane-change curve while rolling into the staging
        # zone so an already-clear gap is entered immediately without stopping.
        return (remaining <= self.arrival_tolerance or
                (not self.observation and remaining <= 15.0))

    # Wall-clock budget for one coordinator tick; the remaining launch stations
    # are scanned (same order) on the following ticks so the merge heartbeat stays fresh.
    STAGING_SEARCH_BUDGET_S = .15

    def choose_staging_station(self, station, pose, objects, rear, front, now):
        """Choose the closest reachable launch point with room for the whole curve."""
        if self.anchor is None or not self.staging_scan:
            preferred = self.stop_station()
            # In stop-and-observe mode the waiting point is a bumper gap.
            # Lateral feasibility governs departure from it, not straight approach.
            fixed_gap = self.observation is not None or self.replay_staging
            first = max(station, preferred if fixed_gap else preferred - 10.)
            self.anchor_center = self.blocker['center'][:2].copy()
            self.anchor = max(station, preferred)
            self.staging_valid = False
            self.staging_scan = None
            if self.target is None:
                self.target_id, self.target = adjacent_line(self.map, self.route_ids, self.base.road,
                                                            self.line.at(rear), self.line.heading(rear))
            self.staging_scan = [float(s) for s in [*np.arange(preferred, first, -.5), first]]
        self.next_staging_check = now + 1.
        static = [o for o in objects if np.linalg.norm(o['velocity']) < .1]
        deadline = time.monotonic() + self.STAGING_SEARCH_BUDGET_S
        while self.staging_scan:
            s = self.staging_scan.pop(0)
            if s <= station:
                # Every remaining station is behind the ego; launch from the current pose.
                s, self.staging_scan = station, []
            launch = (np.array([*pose[:3], 0.]) if s == station else
                      np.array([*self.line.at(s)[:2], self.line.heading(s), 0.]))
            try:
                _, valid = self.entry_curve(launch, max(35., front-s+20.), static)
                if valid:
                    self.anchor = float(s)
                    self.staging_valid = True
                    self.staging_scan = []
                    break
            except ValueError:
                pass
            if self.staging_scan and time.monotonic() >= deadline:
                break

    def gap_clear(self, path, pose, objects, tracks, complete, now):
        returning = self.phase in ('PASS_ACCIDENT', 'WAIT_FOR_LATTICE_RETURN')
        lane = self.line if returning else self.target
        width = min(float(self.map.rows[self.target_id][key]) for key in ('width_start', 'width_end'))
        audit = self.rear_yield.check_lane(lane, width, pose, objects, tracks, complete,
                                          path, now, self.base.cfg, 0., self.maneuver_speed,
                                          include_alongside=not returning, record_tracks=True)
        if not returning:
            if not self.passer_committed:
                self.passer_ids.update(audit['observed_passed_ids'])
            self.update_passer(pose, tracks, complete)
        audit['spatial_admission_clear'] = audit['admission_clear']
        # Swept overlap and passage latches are diagnostics, not accident
        # admission. Always use the execution speed plan and simultaneous body
        # occupancy, including when the spatial corridor happens to be clear.
        audit['admission_clear'] = False
        audit['admission_basis'] = 'TIME_ALIGNED_BODY_TRAJECTORIES'
        self.motion.risk = {}
        if complete and not audit['unknown_rear_ids']:
            self.motion.following = not returning and bool(self.passer_follow)
            prev_ry = self.motion.rear_yield_admission
            self.motion.rear_yield_admission = True
            speed = self.maneuver_speed if returning else self.passing_speed
            checked, _ = self.checked(path, pose, objects, speed)
            self.motion.rear_yield_admission = prev_ry
            audit['time_aligned_check'] = dict(valid=checked is not None,
                reason=self.path_reason, target_speed_mps=self.motion.target_mps,
                risk=dict(self.motion.risk))
            audit['admission_clear'] = checked is not None
            audit['reason'] = 'REAR_TIME_ALIGNED_CLEAR' if checked is not None else self.path_reason
        # Display the same constant-velocity trajectories used by the temporal
        # validator, not the all-times convex hull. Body sizes/uncertainties
        # remain in validate(); a zero-width line never grants permission.
        check_horizon = self.motion.risk.get('prediction_horizon_s', self.rear_yield.horizon)
        by_id = {o['id']: o for o in objects}
        for corridor in self.rear_yield.corridors:
            obj = by_id[corridor['corridor_of']]
            # Show only the near-term prefix of the SAME CV model. The full
            # maneuver validation horizon is not a reliable display forecast.
            # Do not invent a turn when Object Info has no verified turn rate.
            speed = float(np.linalg.norm(obj['velocity']))
            sigma = float(obj.get('velocity_uncertainty',0.))
            horizon = min(check_horizon,1.5,15./max(speed,.1),1./max(sigma,.01))
            times = np.linspace(0., horizon, max(2, int(np.ceil(horizon/.25))+1))
            corridor['prediction_path'] = (np.mean(obj['polygon'],axis=0)[None,:]
                + times[:,None]*np.asarray(obj['velocity'])[None,:])
            corridor['display_horizon_s'] = float(horizon)
            corridor['validation_horizon_s'] = float(check_horizon)
        if not audit['admission_clear']:
            self.reason = audit['reason'] if complete else 'TRAFFIC_OBSERVATION_INCOMPLETE'
        return audit['admission_clear']

    def commit_passer(self):
        if not self.passer_committed:
            self.passer_ids = {self.passer_follow['lead_id']} if self.passer_follow else set()
            self.passer_committed = True

    def update_passer(self, pose, tracks, complete):
        if complete:
            self.passer_ids.intersection_update(t['id'] for t in tracks)
        self.passer_follow = None
        if self.target is None:
            return
        current = [t for t in tracks if t['id'] in self.passer_ids]
        if not current and complete and not self.passer_committed:
            # A vehicle already ahead may never have passed us from behind.
            current = [t for t in tracks if t['id'] != self.blocker['id']
                       and np.linalg.norm(np.mean(t['polygon'], axis=0)[:2] - pose[:2]) <= 60.
                       and np.linalg.norm(t['velocity']) > .5]
        width = min(float(self.map.rows[self.target_id][k]) for k in ('width_start', 'width_end'))
        cruise = self.maneuver_speed
        if self.passer_committed:
            lane = self.target.project(pose[:2])
            rear_clear = self.line.project(pose[:2]).station - self.base.cfg.rear > self.extent()[1]
            if rear_clear and lane.distance < .4 and abs(angle_delta(pose[2], lane.heading)) < .15:
                cruise = self.base.cfg.cruise_mps
        follow = merge_follow_target(self.target, pose, current, cruise,
                                    gap_m=self.entry_gap, front_m=self.base.cfg.front, width=width)
        if follow['lead_id'] is not None:
            self.passer_ids.add(follow['lead_id'])
            self.passer_follow = follow

    @property
    def passing_speed(self):
        return self.passer_follow['target_speed_mps'] if self.passer_follow else self.maneuver_speed

    def checked(self, path, pose, objects, speed):
        full_cruise = max(float(speed), float(self.maneuver_speed))
        if path.get('accident_endpoint') is not None:
            speed = entry_speed_limit(path, self.base.cfg, speed, pose=pose)
        if speed <= 0.:
            self.reason = self.path_reason = 'ACCIDENT_FOLLOW_GAP_HOLD'
            return None, 0.
        self.motion.accident_endpoint = path.get('accident_endpoint')
        self.motion.target_mps = min(speed, route_speed_limit(path['xy'], speed*3.6)/3.6)
        if self.motion.accident_endpoint is not None:
            self.motion.future_cruise_mps = full_cruise
        if (self.observation and not self.gone and self.blocker is not None
                and all(o['id'] != self.blocker['id'] for o in objects)):
            objects = [*objects, self.blocker]
        valid, self.path_reason = self.motion.validate(path, pose, objects)
        self.reason = self.path_reason
        if valid and self.motion.target_mps > 0.:
            return path, self.motion.target_mps
        return None, 0.

    def lattice_return_ready(self, path, pose, objects, tracks, complete, now):
        # Check from the current position, as the final executor will. Keep
        # the original proposal and its timestamps for the actual handoff.
        if path is None or not complete:
            self.reason = 'WAIT_VALID_LATTICE_RETURN' if complete else 'TRAFFIC_OBSERVATION_INCOMPLETE'
            return False
        try:
            remaining = crop_committed(path, pose)
            if not self.gap_clear(remaining, pose, objects, tracks, complete, now):
                return False
            self.motion.accident_endpoint = remaining['xy'][-1]
            self.motion.target_mps = path['speed_mps']
            self.motion.future_cruise_mps = self.motion.target_mps
            valid, self.path_reason = self.motion.validate(remaining, pose, objects if self.gone else [*objects, self.blocker])
        except ValueError as error:
            self.reason = str(error)
            return False
        self.reason = self.path_reason
        return valid

    def extend_passing_lane(self, path, pose, objects):
        """Continue on the same lane while looking for a checked return."""
        remaining = np.linalg.norm(np.diff(path['xy'], axis=0), axis=1).sum()
        if remaining > max(12., pose[3]*2.):
            return None
        end = self.target.project(path['xy'][-1], unique=True)
        ahead = min(25., self.target.length-end.station)
        if (ahead < 3. or end.distance > .15 or
                abs(angle_delta(path['yaw'][-1], end.heading)) > .12):
            return None
        # The next link seam may be outside the permitted road. Only extend
        # as far as one fully checked same-lane segment can actually reach.
        for length in dict.fromkeys((ahead,min(ahead,12.),min(ahead,6.))):
            tail = self.target.slice(end.station,end.station+length,step=self.base.cfg.step)[1:,:2]
            xy = np.vstack([path['xy'],tail])
            delta = np.gradient(xy,axis=0)
            extended = dict(path,xy=xy,yaw=np.unwrap(np.arctan2(delta[:,1],delta[:,0])))
            result = self.checked(extended,pose,objects,self.passing_speed)
            if result[0] is not None:
                self.path = extended
                return result
        return None

    def straight_approach(self, pose, objects, station, remaining):
        self.phase = 'APPROACH_ACCIDENT'
        self.distance = self.stop_station() + self.wait_gap - station
        self.motion.future_cruise_mps = None
        window = self.base.global_window(station, remaining + APPROACH_TRACKING_TAIL_M)
        delay = self.base.prefix_reaction*self.base.prefix_deceleration
        speed = math.sqrt(delay**2+2*self.base.prefix_deceleration*remaining)-delay
        # Keep the confirmed accident footprint, even through a partial scan.
        scene = [*objects, self.blocker]
        result = self.checked(window, pose, scene, min(self.base.cfg.cruise_mps, speed))
        if result[0] is None and self.reason in ('FULL_BODY_COLLISION', 'MERGE_PREDICTED_BODY_COLLISION'):
            prefix, limit, audit = checked_merge_prefix(window, pose, scene, self.motion, self.motion.target_mps)
            if prefix is not None:
                self.reason = audit['reason']
                return prefix, limit
        return result

    def update(self, pose, objects, stationary, complete, now, *, traffic_tracks, approach_objects=None,
               lattice_return=None):
        at = self.line.project(pose[:2], unique=True)
        if self.blocker is None:
            self.blocker = self.detect(pose, stationary)
            if self.blocker is None:
                return None
            self.phase = 'APPROACH_ACCIDENT'
        elif not self.observation and self.phase in ('APPROACH_ACCIDENT', 'WAIT_FOR_GAP', 'WAIT_FOR_LATTICE_RETURN') and complete:
            current = next((o for o in stationary if o['id'] == self.blocker['id']), None)
            if current is None:
                self.missing_blocker_frames += 1
                if self.missing_blocker_frames >= 3:
                    self.reset()
                    return None
            else:
                self.missing_blocker_frames = 0
                if np.linalg.norm(current['center'][:2]-self.blocker['center'][:2]) > .5:
                    self.anchor = self.preview = None
                self.blocker = current
        rear, front = self.extent()
        self.distance = self.stop_station() + self.wait_gap - at.station
        if self.passer_ids:
            self.update_passer(pose, traffic_tracks, complete)
        if self.path is None:
            # While holding at a searched staging point, consume the incoming
            # stop observations before repeating the full lane-geometry search.
            can_retry = not self.observation or self.observation.ready
            if self.anchor is None or (can_retry and not self.staging_valid
                                       and (now >= self.next_staging_check or self.staging_scan)
                                       and at.station < rear):
                try:
                    self.preview = None
                    self.stable_gap(False)
                    self.choose_staging_station(at.station, pose, objects, rear, front, now)
                except ValueError as error:
                    self.reason = str(error)
                    remaining = self.stop_station() - at.station
                    if self.observation and remaining > self.arrival_tolerance:
                        return self.straight_approach(pose, objects, at.station, remaining)
                    return None, 0.
            remaining = self.anchor-at.station
            if not self.can_check_entry(remaining, pose[3]):
                return self.straight_approach(pose, objects if approach_objects is None else approach_objects,
                                              at.station, remaining)
            if self.observation and not self.observation.ready:
                if self.target is None:
                    try:
                        self.target_id, self.target = adjacent_line(self.map, self.route_ids, self.base.road,
                                                                    self.line.at(rear), self.line.heading(rear))
                    except ValueError:
                        pass
                if self.target is not None and not self.staging_valid and abs(pose[3]) <= .3:
                    static = [o for o in objects if np.linalg.norm(o['velocity']) < .1]
                    fitted = self.entry_job.poll(self.target, pose, self.base, static)
                    if fitted is not None:
                        valid, _ = self.base.validate(fitted, pose, static,
                            curvature_limit_m_inv=entry_curvature_limit(self.base.cfg))
                        if valid:
                            self.preview, self.staging_valid = fitted, True
                            self.generation += 1
                self.phase = 'APPROACH_ACCIDENT'
                self.reason = 'OBSERVING_STOPPED_LEAD'
                self.stable_gap(False)
                return None, 0.
            if self.observation and abs(pose[3]) > .3:
                self.phase = 'APPROACH_ACCIDENT'
                self.reason = 'WAIT_FOR_EGO_STOP'
                self.stable_gap(False)
                return None, 0.
            self.phase = 'WAIT_FOR_GAP'
            try:
                if self.target is None:
                    self.target_id, self.target = adjacent_line(self.map, self.route_ids, self.base.road,
                                                                self.line.at(rear), self.line.heading(rear))
                if at.station-self.base.cfg.rear > front + (self.pass_clearance if self.observation else 0.):
                    target_at = self.target.project(pose[:2], unique=True)
                    if target_at.distance < .4 and abs(angle_delta(pose[2], target_at.heading)) < .15:
                        # A separately driven outbound curve can finish without a planner commit.
                        # Hand back the original lattice proposal with its native execution checks.
                        self.phase = 'WAIT_FOR_LATTICE_RETURN'
                        self.path_reason = None
                        if self.preview is not None:
                            self.rear_yield.reset()
                            self.preview = None
                        if not self.lattice_return_ready(lattice_return, pose, objects, traffic_tracks, complete, now):
                            return None, 0.
                        self.reset()
                        return None
                if (self.preview is None or np.linalg.norm(self.preview['xy'][0]-pose[:2]) > .25
                        or abs(angle_delta(self.preview['yaw'][0], pose[2])) > .08):
                    static = [o for o in objects if np.linalg.norm(o['velocity']) < .1]
                    self.preview, self.staging_valid = self.entry_curve(pose, max(35., front-at.station+20.), static)
                    self.stable_gap(False)
                    self.generation += 1
                    self.safe_ns = self.approved_ns = None
            except ValueError as error:
                self.reason = str(error)
                return None, 0.
            if not self.staging_valid:
                static = [o for o in objects if np.linalg.norm(o['velocity']) < .1]
                fitted = self.entry_job.poll(self.target, pose, self.base, static)
                if fitted is not None:
                    valid, _ = self.base.validate(fitted, pose, static,
                        curvature_limit_m_inv=entry_curvature_limit(self.base.cfg))
                    if valid:
                        self.preview, self.staging_valid = fitted, True
                        self.stable_gap(False)
                        self.generation += 1
                        self.safe_ns = self.approved_ns = None
            path = self.preview
            self.motion.future_cruise_mps = self.maneuver_speed
            clear = self.gap_clear(path, pose, objects, traffic_tracks, complete, now)
            gap_reason = self.reason
            self.motion.following = bool(self.passer_follow)
            result = self.checked(path, pose, objects, self.passing_speed)
            if not clear:
                self.reason = gap_reason
            confirmed = self.stable_gap(clear and result[0] is not None)
            if clear and result[0] is not None and not confirmed:
                self.reason = 'CONFIRMING_SAFE_GAP'
            if not confirmed:
                if remaining > self.arrival_tolerance:
                    return self.straight_approach(pose, objects if approach_objects is None else approach_objects,
                                                  at.station, remaining)
                if self.path_reason == 'FULL_BODY_COLLISION':
                    self.staging_valid = False
                return None, 0.
            self.safe_ns = self.clock_ns() if self.clock_ns else None
            self.path = path
            self.phase = 'LANE_CHANGE'
            self.approved_ns = self.clock_ns() if self.clock_ns else None
            self.change_started = now
            self.departed = True
            self.commit_passer()
            self.motion.rear_yield_admission = True
            self.motion.committed_tracking = True
            return result

        if not complete and not self.departed:
            self.stable_gap(False)
            self.reason = 'TRAFFIC_OBSERVATION_INCOMPLETE'
            return None, 0.
        # The controller can still be at rest after the planner has admitted
        # entry. Recheck the complete gap until the vehicle actually starts rolling.
        if not self.departed:
            self.departed = (np.linalg.norm(pose[:2]-self.path['xy'][0]) > .15 or float(pose[3]) > .35)
            if not self.departed:
                path = crop_committed(self.path, pose)
                clear = self.gap_clear(path, pose, objects, traffic_tracks, complete, now)
                gap_reason = self.reason
                self.motion.following = bool(self.passer_follow)
                result = self.checked(path, pose, objects, self.passing_speed)
                if not clear:
                    self.reason = gap_reason
                confirmed = self.stable_gap(clear and result[0] is not None)
                if not confirmed:
                    if clear and result[0] is not None:
                        self.reason = 'CONFIRMING_SAFE_GAP'
                    self.phase = 'WAIT_FOR_GAP'
                    self.safe_ns = self.approved_ns = None
                    return None, 0.
                if self.approved_ns is None and self.clock_ns:
                    self.safe_ns = self.clock_ns()
                    self.phase = 'LANE_CHANGE'
                    self.approved_ns = self.clock_ns()
                self.phase = 'LANE_CHANGE'
                return result
            self.commit_passer()
            self.phase = 'LANE_CHANGE'
            self.motion.rear_yield_admission = True
        self.motion.committed_tracking = self.departed
        if self.departed:
            self.motion.rear_yield_admission = True
        target_at = self.target.project(pose[:2])
        if (self.phase == 'LANE_CHANGE' and target_at.distance < .45
                and abs(angle_delta(pose[2], target_at.heading)) < .18):
            self.phase = 'PASS_ACCIDENT'
            self.rear_yield.reset()
        clearance = at.station - self.base.cfg.rear - front
        passed = clearance > self.pass_clearance or self.gone
        if (self.phase in ('PASS_ACCIDENT', 'RETURN_TO_GLOBAL_PATH')
                and (passed or not self.observation and clearance > 0.)
                and lattice_return is not None
                and self.lattice_return_ready(lattice_return, pose, objects, traffic_tracks, complete, now)):
            self.reset()
            return None
        if self.phase == 'PASS_ACCIDENT' and passed:
            try:
                if self.return_line is None:
                    self.return_line = smooth_lane(Line(self.line.slice(max(0., at.station-8.),
                        min(self.line.length, at.station+100.), step=self.base.cfg.step)), return_to_route=True)
                back = self.curve(self.return_line, pose, min(55., self.line.length-at.station))
                result = self.checked(back, pose, objects, self.maneuver_speed)
                if result[0] is not None and self.gap_clear(back, pose, objects, traffic_tracks, complete, now):
                    self.generation += 1
                    self.safe_ns = self.clock_ns() if self.clock_ns else None
                    self.path = back
                    self.approved_ns = self.clock_ns() if self.clock_ns else None
                    self.phase = 'RETURN_TO_GLOBAL_PATH'
                    self.return_reason = 'VALIDATED_RETURN'
                    return result
                self.return_reason = self.reason
            except ValueError as error:
                self.return_reason = str(error)
        if (self.phase == 'RETURN_TO_GLOBAL_PATH' and at.distance < .28
                and abs(angle_delta(pose[2], at.heading)) < .12):
            self.reset()
            return None
        try:
            path = crop_committed(self.path, pose)
        except ValueError:
            path = None
        outbound = self.phase in ('LANE_CHANGE', 'PASS_ACCIDENT')
        self.motion.following = outbound and bool(self.passer_follow)
        if self.phase == 'PASS_ACCIDENT' and path is not None:
            try:
                extended = self.extend_passing_lane(path, pose, objects)
                if extended is not None:return extended
            except ValueError as error:
                self.return_reason = str(error)
        result = (self.checked(path, pose, objects, self.passing_speed if outbound else self.maneuver_speed)
                  if path is not None else (None, 0.))
        if self.phase == 'RETURN_TO_GLOBAL_PATH' and (
                result[0] is None or (path is not None and tracking_margin(path, pose)['refresh'])):
            try:
                if self.return_line is None or self.return_line.length - self.return_line.project(pose[:2]).station < 22.:
                    self.return_line = smooth_lane(Line(self.line.slice(max(0., at.station-8.),
                        min(self.line.length, at.station+100.), step=self.base.cfg.step)), return_to_route=True)
                back = self.curve(self.return_line, pose, min(55., self.line.length-at.station))
                rechecked = self.checked(back, pose, objects, self.maneuver_speed)
                if rechecked[0] is not None and (at.distance <= 1.8 or self.gap_clear(back, pose, objects, traffic_tracks, complete, now)):
                    self.generation += 1
                    self.path = back
                    self.return_reason = 'REANCHORED_RETURN'
                    return rechecked
            except ValueError as error:
                self.return_reason = str(error)
        elif self.phase == 'LANE_CHANGE' and self.departed and result[0] is None and self.path_reason in ('ENTRY_MISMATCH', 'FULL_BODY_COLLISION'):
            try:
                static = [o for o in objects if np.linalg.norm(o['velocity']) < .1]
                re_path, ok = self.entry_curve(pose, max(35., front-at.station+20.), static)
                if ok:
                    rechecked = self.checked(re_path, pose, objects, self.passing_speed)
                    if rechecked[0] is not None:
                        self.generation += 1
                        self.path = re_path
                        return rechecked
            except ValueError:
                pass
        return result
