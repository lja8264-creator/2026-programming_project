"""Stop-line behavior in route arc metres, seconds and m/s; ROS-free."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TrafficFsmSettings:
    front_m: float = 3.5
    stop_margin_m: float = 1.
    deceleration_mps2: float = 1.
    response_s: float = .5
    approach_m: float = 130.
    signal_timeout_s: float = .5
    green_confirm_s: float = .15
    green_confirm_frames: int = 2
    stopped_speed_mps: float = .15
    red_confirm_s: float = 0.
    red_confirm_frames: int = 2

    def validate(self):
        if (not all(math.isfinite(v) and v > 0 for v in (self.front_m, self.stop_margin_m,
            self.deceleration_mps2, self.response_s, self.approach_m, self.signal_timeout_s,
            self.green_confirm_s, self.stopped_speed_mps)) or self.green_confirm_frames < 2):
            raise ValueError('Invalid traffic FSM settings')
        if (not math.isfinite(self.red_confirm_s) or not 0<=self.red_confirm_s<=.2
                or type(self.red_confirm_frames) is not int or self.red_confirm_frames<2):
            raise ValueError('Invalid red confirmation settings')


class TrafficLightFSM:
    def __init__(self, settings=None):
        self.cfg = settings or TrafficFsmSettings();self.cfg.validate()
        self.target = None;self.color = 'UNKNOWN';self.observed_at = None
        self.last_key = None;self.green_since = None;self.green_frames = 0
        self.green_ready = False;self.crossing = False
        self.pending_red_since=None;self.pending_red_frames=0

    def set_target(self, key):
        if key != self.target:
            self.target = key;self.color = 'UNKNOWN';self.observed_at = None
            self.last_key = None;self.green_since = None;self.green_frames = 0
            self.green_ready = False;self.crossing = False
            self.pending_red_since=None;self.pending_red_frames=0

    def observe(self, color, stamp, now, *, debounce_red=False):
        if color not in ('STOP', 'GO', 'UNKNOWN') or not all(math.isfinite(x) for x in (stamp, now)):
            raise ValueError('Invalid traffic observation')
        if not 0 <= now-stamp <= self.cfg.signal_timeout_s:return
        if self.last_key is not None and stamp <= self.last_key:return
        if (debounce_red and color=='STOP' and self.cfg.red_confirm_s>0
                and self.green_ready and self.color=='GO' and self.observed_at is not None
                and 0<=now-self.observed_at<=self.cfg.signal_timeout_s):
            self.last_key=stamp
            if self.pending_red_since is None:self.pending_red_since=stamp
            self.pending_red_frames+=1
            if (self.pending_red_frames<self.cfg.red_confirm_frames
                    or stamp-self.pending_red_since<self.cfg.red_confirm_s):return
        # A frame with no matched lamp is not evidence of red. While a green
        # seen within the timeout is being confirmed (or held), skip it
        # instead of restarting confirmation; freshness still expires from
        # the last real green, and any red/yellow frame resets immediately.
        if (color == 'UNKNOWN' and self.color == 'GO' and self.observed_at is not None
                and 0 <= stamp-self.observed_at <= self.cfg.signal_timeout_s):
            self.last_key = stamp;return
        self.pending_red_since=None;self.pending_red_frames=0
        previous = self.observed_at;self.last_key = stamp;self.observed_at = stamp;self.color = color
        if color != 'GO':
            self.green_since = None;self.green_frames = 0;self.green_ready = False
        else:
            if previous is None or stamp-previous > self.cfg.signal_timeout_s or self.green_since is None:
                self.green_since = stamp;self.green_frames = 0;self.green_ready = False
            self.green_frames += 1
            self.green_ready = self.green_frames >= self.cfg.green_confirm_frames and stamp-self.green_since >= self.cfg.green_confirm_s

    def update(self, distance_to_line_m, speed_mps, now, cruise_mps):
        if not all(math.isfinite(x) for x in (distance_to_line_m, speed_mps, now, cruise_mps)) or cruise_mps < 0:
            raise ValueError('Invalid traffic state')
        c = self.cfg;bumper_distance = distance_to_line_m-c.front_m
        remaining = bumper_distance-c.stop_margin_m
        fresh = self.observed_at is not None and 0 <= now-self.observed_at <= c.signal_timeout_s
        # Ignore a brief red only while enough distance remains to stop even
        # after the complete confirmation delay. Near the line, apply it now.
        red_pending=self.pending_red_since is not None
        stop_distance=abs(speed_mps)**2/(2*c.deceleration_mps2)+abs(speed_mps)*(c.response_s+c.red_confirm_s)
        urgent_near_line=(abs(speed_mps)>=1.5 and 0.<remaining<=stop_distance+.5)
        pending_requires_stop=red_pending and (not fresh or now-self.pending_red_since>=c.red_confirm_s
            or urgent_near_line)
        # Commit only a crossing already entered under a fresh confirmed go.
        if self.crossing or bumper_distance <= 0 and self.green_ready and fresh and not pending_requires_stop:
            self.crossing = True
            return dict(state='CROSSING', speed_limit_mps=cruise_mps, stop=False, remaining_m=remaining)
        if distance_to_line_m > c.approach_m:
            return dict(state='CRUISE', speed_limit_mps=cruise_mps, stop=False, remaining_m=remaining)
        if fresh and self.color == 'GO' and self.green_ready and not pending_requires_stop:
            return dict(state='PROCEED', speed_limit_mps=cruise_mps, stop=False, remaining_m=remaining)
        # Unknown/stale signal cannot silently remove a mapped stop obligation.
        reaction = c.deceleration_mps2*c.response_s
        cap = max(0., math.sqrt(reaction**2+2*c.deceleration_mps2*max(0., remaining))-reaction)
        cap = min(cruise_mps, cap)
        if remaining <= .22:cap = 0.
        label = 'RED' if pending_requires_stop or fresh and self.color == 'STOP' else 'UNKNOWN'
        state = ('STOPPED_' if abs(speed_mps) <= c.stopped_speed_mps and cap == 0 else 'APPROACH_')+label
        return dict(state=state, speed_limit_mps=cap, stop=cap <= 0., remaining_m=remaining,
                    late_braking=abs(speed_mps)**2/(2*c.deceleration_mps2)+abs(speed_mps)*c.response_s > max(0., remaining)+.5)
