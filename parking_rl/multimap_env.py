"""Episode-level map mixing and curriculum with immutable explicit evaluations."""
import copy
import hashlib
import json
import math
from pathlib import Path
import pickle
import numpy as np
from .generalization_env import GeneralizationParkingEnv, RepeatedShiftPenalty
from .generalization_maps import map_config
from .geometry import rotation,wrap,intersects,box,contained
from .model import footprint
from .paint import PaintLines
from .reverse_entry_progress import BayEntryProgress, ReverseEntryProgress
from .medium_starts import EDITABLE_TIERS, medium_options, saved_starts


class MultiMapParkingEnv(GeneralizationParkingEnv):
    def __init__(self,config,**kwargs):
        self.root_config=copy.deepcopy(config)
        from .env import load_config
        if isinstance(config,(str,Path)):self.root_config=load_config(config)
        rule=self.root_config['multimap_training'];path=Path(rule['catalog'])
        self.catalog=json.loads(path.read_text());self.entries={e['key']:e for e in self.catalog['entries']}
        diversity = rule.get('start_diversity')
        if diversity:
            values = [diversity[k] for k in ('automatic_probability', 'exact_probability', 'position_m', 'yaw_deg')]
            mirror_prob = float(diversity.get('mirror_goal_probability', 0.))
            if (not all(math.isfinite(v) for v in values) or min(values) < 0 or
                    sum(values[:2]) > 1 or not 0 < diversity['position_m'] <= 1 or
                    not 0 < diversity['yaw_deg'] <= 30 or
                    isinstance(diversity.get('mirror_goal_probability', 0.), bool) or
                    not math.isfinite(mirror_prob) or not 0. <= mirror_prob <= 1.):
                raise ValueError('Invalid start diversity configuration')
        self.valid_entry_starts = {}
        self.full_entry_credit = float(rule.get('target_entry_bonus', 0.))
        if not math.isfinite(self.full_entry_credit) or self.full_entry_credit < 0:
            raise ValueError('Target entry bonus must be finite and nonnegative')
        max_parallel_deg = rule.get('parallel_entry_max_angle_deg')
        if max_parallel_deg is not None and (not math.isfinite(float(max_parallel_deg)) or not 0 < float(max_parallel_deg) <= 90):
            raise ValueError('Parallel entry max angle must be in (0, 90]')
        self.parallel_entry_max_angle_rad = None if max_parallel_deg is None else math.radians(float(max_parallel_deg))
        max_rear_deg = rule.get('rear_entry_max_angle_deg')
        if max_rear_deg is not None and (not math.isfinite(float(max_rear_deg)) or not 0 < float(max_rear_deg) <= 90):
            raise ValueError('Rear entry max angle must be in (0, 90]')
        self.rear_entry_max_angle_rad = None if max_rear_deg is None else math.radians(float(max_rear_deg))
        self.native_stage_probability = float(rule.get('native_stage_probability', 0.))
        if not math.isfinite(self.native_stage_probability) or not 0 <= self.native_stage_probability <= .5:
            raise ValueError('Native stage probability must be in [0, 0.5]')
        block_rear_deg = rule.get('misaligned_entry_block_rear_deg')
        if block_rear_deg is not None and (not math.isfinite(float(block_rear_deg)) or not 0 < float(block_rear_deg) <= 180):
            raise ValueError('misaligned_entry_block_rear_deg must be in (0, 180]')
        self.misaligned_entry_block_rear_rad = None if block_rear_deg is None else math.radians(float(block_rear_deg))
        block_par_deg = rule.get('misaligned_entry_block_parallel_deg')
        if block_par_deg is not None and (not math.isfinite(float(block_par_deg)) or not 0 < float(block_par_deg) <= 180):
            raise ValueError('misaligned_entry_block_parallel_deg must be in (0, 180]')
        self.misaligned_entry_block_parallel_rad = None if block_par_deg is None else math.radians(float(block_par_deg))
        self.rear_recovery = rule.get('rear_recovery')
        if self.rear_recovery is not None:
            if not isinstance(self.rear_recovery, dict):
                raise ValueError('rear_recovery must be a mapping')
            prob = self.rear_recovery.get('probability')
            share = self.rear_recovery.get('unwind_share', .5)
            dock = self.rear_recovery.get('dock_share', 0.)
            aisle_turn = self.rear_recovery.get('aisle_turn_share', 0.)
            if (isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(prob) or not 0 <= float(prob) <= .5
                    or isinstance(share, bool) or not isinstance(share, (int, float)) or not math.isfinite(share) or not 0 <= float(share) <= 1.
                    or isinstance(dock, bool) or not isinstance(dock, (int, float)) or not math.isfinite(dock) or not 0 <= float(dock) <= 1.
                    or isinstance(aisle_turn, bool) or not isinstance(aisle_turn, (int, float)) or not math.isfinite(aisle_turn) or not 0 <= float(aisle_turn) <= 1.
                    or float(share) + float(dock) + float(aisle_turn) > 1. + 1e-9):
                raise ValueError('Invalid rear_recovery configuration')
        target_weights = rule.get('target_sampling_weights')
        if target_weights is not None:
            if (not isinstance(target_weights, dict) or not all(
                    isinstance(k, str) and not isinstance(v, bool) and isinstance(v, (int, float))
                    and math.isfinite(float(v)) and float(v) > 0.
                    for k, v in target_weights.items())):
                raise ValueError('Invalid target_sampling_weights configuration')
            self.target_sampling_weights = {k: float(v) for k, v in target_weights.items()}
        else:
            self.target_sampling_weights = {}
        self.parallel_bridge = rule.get('parallel_bridge')
        if self.parallel_bridge is not None:
            if not isinstance(self.parallel_bridge, dict):
                raise ValueError('parallel_bridge must be a mapping')
            prob = self.parallel_bridge.get('probability')
            inf_share = self.parallel_bridge.get('inflection_share', .4)
            step_share = self.parallel_bridge.get('stepover_share', .35)
            if (isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(prob) or not 0 <= float(prob) <= .5
                    or isinstance(inf_share, bool) or not isinstance(inf_share, (int, float)) or not math.isfinite(inf_share) or not 0 <= float(inf_share) <= 1.
                    or isinstance(step_share, bool) or not isinstance(step_share, (int, float)) or not math.isfinite(step_share) or not 0 <= float(step_share) <= 1.
                    or float(inf_share) + float(step_share) > 1. + 1e-9):
                raise ValueError('Invalid parallel_bridge configuration')
        min_other_clr = rule.get('min_other_bay_start_clearance_m')
        if min_other_clr is not None:
            if isinstance(min_other_clr, bool) or not isinstance(min_other_clr, (int, float)) or not math.isfinite(min_other_clr) or not 0. <= float(min_other_clr) <= .5:
                raise ValueError('min_other_bay_start_clearance_m must be in [0, 0.5]')
            self.min_other_bay_start_clearance_m = float(min_other_clr)
        else:
            self.min_other_bay_start_clearance_m = None
        self.exclude_parallel_targets = bool(rule.get('exclude_parallel_targets', False))
        occ_par = rule.get('occupy_parallel_bays_probability', 0.)
        if isinstance(occ_par, bool) or not isinstance(occ_par, (int, float)) or not math.isfinite(occ_par) or not 0. <= float(occ_par) <= 1.:
            raise ValueError('occupy_parallel_bays_probability must be in [0, 1]')
        self.occupy_parallel_bays_probability = float(occ_par)
        soft = rule.get('soft_bay_intrusion')
        if soft is not None:
            keys = ('max_depth_m', 'cost_per_s', 'depth_cost_per_m_s', 'max_seconds')
            if (not isinstance(soft, dict) or set(soft) - set(keys) or any(
                    isinstance(soft.get(k), bool) or not isinstance(soft.get(k), (int, float))
                    or not math.isfinite(float(soft[k])) for k in keys)
                    or not 0. < float(soft['max_depth_m']) <= .6 or float(soft['cost_per_s']) < 0.
                    or float(soft['depth_cost_per_m_s']) < 0. or not 0. < float(soft['max_seconds']) <= 30.):
                raise ValueError('Invalid soft_bay_intrusion configuration')
            soft = {k: float(soft[k]) for k in keys}
        self.soft_bay_intrusion = soft
        self._soft_region_cache = None
        self.bay_intrusion_seconds = 0.
        self._training_episode = False
        self.bay_entry = None
        self.short_shift_rule = rule.get('repeated_short_shift')
        self.maneuver_quality_rule = rule.get('maneuver_quality')
        self.maneuver_quality = None
        if self.maneuver_quality_rule:
            from .maneuver_quality import ManeuverQuality
            ManeuverQuality(self.maneuver_quality_rule)
        if self.short_shift_rule is not None and not all(
                math.isfinite(self.short_shift_rule[k]) and self.short_shift_rule[k] > 0
                for k in ('distance_m','max_cost')):
            raise ValueError('Repeated shift distance and maximum cost must be positive and finite')
        self.entry_mix = rule.get('entry_mix')
        if self.entry_mix:
            weights = np.array(self.entry_mix['probabilities'], dtype=float)
            tiers_by_count = {3: ('easy','medium','hard'), 4: ('easy','medium','upper_middle','hard'),
                              5: ('easy','lower_middle','medium','upper_middle','hard')}
            self.entry_tiers = tiers_by_count.get(weights.size, ())
            if (weights.shape != (len(self.entry_tiers),) or not self.entry_tiers or
                    not np.isfinite(weights).all() or min(weights) <= 0 or
                    weights[self.entry_tiers.index('medium')] <= .15 or not np.isclose(weights.sum(), 1.)):
                raise ValueError('Invalid entry probabilities or insufficient medium share for difficulty increases')
            if 'start_bank' in self.entry_mix:
                bank = Path(self.entry_mix['start_bank']).read_bytes()
                if hashlib.sha256(bank).hexdigest() != self.entry_mix['start_bank_sha256']:
                    raise ValueError('Entry start bank changed')
                for item in json.loads(bank):
                    opt = item['options']
                    if self.entries[opt['map_key']]['split'] != 'train' or opt['start_kind'] != 'entry_'+item['tier']:
                        raise ValueError('Invalid training entry bank')
                    bank_tier = item['tier']
                    if bank_tier == 'parallel_aligned':
                        bank_tier = f"parallel_aligned_{item['alignment_level']}"
                    self.valid_entry_starts[(opt['map_key'], opt['bay_index'], bank_tier)] = opt
        self.set_entry_mix_level(rule.get('entry_mix_level', 0))
        self.set_parallel_alignment_level(rule.get('parallel_alignment_level', 0))
        self.maneuver_starts={}
        self.maneuver_replay=rule.get('successful_start_replay')
        if self.maneuver_replay:
            replay=self.maneuver_replay
            if not 0<replay['probability']<=.5 or not 0<=replay['position_m']<=.25 or not 0<=replay['yaw_deg']<=8:
                raise ValueError('Invalid successful start replay configuration')
            content=Path(replay['path']).read_bytes()
            if hashlib.sha256(content).hexdigest()!=replay['sha256']:raise ValueError('Maneuver replay bank changed')
            for row in json.loads(content):
                if self.entries[row['map_key']]['split']!='train':raise ValueError('Replay starts must use training maps')
                self.maneuver_starts.setdefault((row['map_key'],row['bay_index']),[]).append(row)
        self.recovery_starts = {}
        self.recovery_probability = 0.
        if 'boundary_recovery' in rule:
            recovery = rule['boundary_recovery']
            self.recovery_probability = float(recovery['probability'])
            if not 0 < self.recovery_probability < 1:
                raise ValueError('Invalid boundary recovery probability')
            data = Path(recovery['starts']).read_bytes()
            if hashlib.sha256(data).hexdigest() != recovery['sha256']:
                raise ValueError('Boundary recovery starts changed')
            for row in json.loads(data):
                key = row['map_key']
                if self.entries[key]['split'] != 'train' or row['start_kind'] != 'parallel_boundary_recovery':
                    raise ValueError('Invalid boundary recovery start')
                self.recovery_starts.setdefault(key, []).append(row)
        self.map_specs={};self.map_rng=np.random.default_rng();self.map_seeded=False
        self.current_map=None;self.curriculum_stage=int(rule.get('start_stage',0));self.pending_stage=None
        self.episode_curriculum_stage=self.curriculum_stage
        for name in ('previous_stage_replay_probability','next_stage_probability'):
            probability=float(rule.get(name,0.))
            if not np.isfinite(probability)or not 0.<=probability<=1.:raise ValueError('Invalid curriculum probability: '+name)
        if sum(float(rule.get(k,0.))for k in ('previous_stage_replay_probability','next_stage_probability'))>1.:
            raise ValueError('Curriculum replay and preview probabilities exceed one')
        self.map_episode_counts={};self.training_pool='mixed_map'
        main=self._read_map('main');super().__init__(map_config(self.root_config,main),**kwargs)
        self._install_map('main')

    def _read_map(self,key):
        if key not in self.entries:raise ValueError('Unknown map key: '+str(key))
        if key not in self.map_specs:
            entry=self.entries[key];data=Path(entry['path']).read_bytes()
            if hashlib.sha256(data).hexdigest()!=entry['sha256']:raise ValueError('Map geometry/hash changed')
            self.map_specs[key]=json.loads(data)
        return self.map_specs[key]

    def _install_map(self,key):
        if key==self.current_map:return
        spec=self._read_map(key);c=map_config(self.root_config,spec)
        self.config=c;self.c=c['vehicle'];self.sim=c['simulation'];self.base_bounds=list(spec['bounds'])
        paint_config=dict(c,line_rules=dict(c.get('line_rules',{}),enabled=True,exclude_target_entrance=False))
        self.observed_paint=PaintLines(paint_config,c['layout']['bays'][0]).polygons
        self.current_map=key
        for name in ('_bucket_groups','_pool_groups','_scenario_groups'):
            if hasattr(self,name):delattr(self,name)

    def set_worker_index(self,index,count):
        super().set_worker_index(index,count)

    def queue_curriculum_stage(self,stage):
        if isinstance(stage,bool)or stage not in range(4):raise ValueError('Invalid curriculum stage')
        self.pending_stage=int(stage)

    def set_entry_mix_level(self, level):
        if level not in (0, 1, 2, 3):
            raise ValueError('Invalid mixed entry difficulty level')
        self.entry_mix_level = level

    def set_parallel_alignment_level(self, level):
        if level not in (0, 1, 2):
            raise ValueError('Invalid parallel alignment level')
        self.parallel_alignment_level = level

    def _entry_tier(self):
        weights = list(self.entry_mix['probabilities'])
        shift = .05 * self.entry_mix_level
        weights[self.entry_tiers.index('medium')] -= shift
        weights[-1] += shift
        return self.map_rng.choice(self.entry_tiers, p=weights)

    def _parallel_approach_side(self, spec, index, turn):
        if spec['layout'].get('map_catalog', {}).get('procedural', False):
            return 1.
        bay = spec['layout']['bays'][index]
        row = next(r for r in spec['full_starts'] if r['bay_index']==index and r['start_kind']=='parallel_full_outside')
        state = row['state']
        return np.sign((np.array([state['x']-bay['x'],state['y']-bay['y']]) @ turn)[1])

    def _entry_options(self, index, tier):
        rng = self.map_rng
        spec = self._read_map(self.current_map)
        bay = self.config['layout']['bays'][index]
        parallel = bay.get('parking_style') == 'parallel'
        procedural = spec['layout'].get('map_catalog', {}).get('procedural', False)
        turn = rotation(bay['yaw'])
        if tier == 'lower_middle':
            easy = self._entry_options(index, 'easy')
            medium = self._entry_options(index, 'medium')['state']
            state = easy['state']
            for axis in ('x', 'y'):
                state[axis] = (state[axis] + medium[axis]) / 2
            state['yaw'] = wrap(state['yaw'] + .5*wrap(medium['yaw'] - state['yaw']))
            state['gear'] = int(rng.choice([-1, 1]))
            easy['start_kind'] = 'entry_lower_middle'
            return easy
        if tier == 'parallel_aligned':
            if not parallel:
                raise ValueError('Aligned reverse starts require a parallel bay')
            # Start just beyond the parking tolerance, with the rear axle
            # ahead of its goal. Reverse travel is required to finish.
            spare_length = bay['depth'] - self.c['front'] - self.c['rear']
            compact = spare_length < 1.
            lateral = rng.uniform(-.14,.14) if compact else rng.uniform(-.035,.035)
            radius = self.sim['success_position'] + (rng.uniform(.002,.055) if compact else rng.uniform(.025,.22))
            distance = math.sqrt(max(0., radius**2-lateral**2))
            offset = (self.c['front'] - self.c['rear']) / 2
            xy = np.array([bay['x'], bay['y']]) + turn @ [distance-offset, lateral]
            low, high = ((0., 1.), (1., 3.), (3., 5.))[self.parallel_alignment_level]
            yaw = wrap(bay['yaw'] + math.radians(rng.choice([-1, 1])*rng.uniform(low,high)))
            return dict(stage=3, bay_index=index, start_kind='entry_parallel_aligned', randomize_guard=True,
                        state=dict(x=float(xy[0]), y=float(xy[1]), yaw=yaw, speed=0., steer=0., gear=-1))
        if tier == 'hard':
            if procedural:
                tile = spec['layout']['map_catalog']['tiles'][bay['id']]
                xy = np.asarray(tile['origin']) + [rng.uniform(-6., 6.), rng.uniform(1.5, tile['aisle_width']-1.2)]
                yaw = rng.choice([0., math.pi]) + rng.uniform(-.15, .15)
            else:
                kinds = ('near_bay_before', 'near_bay_alongside', 'near_bay_past', 'parallel_full_outside')
                rows = [r for r in spec['full_starts'] if r['bay_index']==index and r['start_kind'] in kinds]
                if not rows:
                    raise ValueError(f"No aisle starts for {self.current_map}/{bay['id']}")
                state = rows[rng.integers(len(rows))]['state']
                xy = np.array([state['x'], state['y']]) + rng.uniform(-.25, .25, 2)
                yaw = state['yaw'] + rng.uniform(-.09, .09)
        elif tier == 'upper_middle':
            # Start beside the entrance, already facing approximately along the
            # bay. Leave room for reversing the rear axle into the target.
            angle = math.radians(rng.uniform(12., 30.))
            if parallel:
                side = self._parallel_approach_side(spec, index, turn)
                angle = side * math.radians(rng.uniform(6., 24.))
                along = rng.uniform(-1.6, 2.5)
                across = side*(bay['width']/2 + self.c['width']/2 + self.c['rear']*abs(math.sin(angle)) + rng.uniform(.1,.65))
            else:
                angle *= rng.choice([-1,1])
                along = bay['depth']/2 + self.c['rear']*math.cos(angle) + self.c['width']/2*abs(math.sin(angle)) + rng.uniform(.1,1.5)
                across = rng.uniform(-.85,.85)
            xy = np.array([bay['x'],bay['y']]) + turn @ [along,across]
            yaw = bay['yaw'] + angle
        else:
            easy = tier == 'easy'
            if parallel:
                # Parallel bays open along their long side. Derive the approach
                # side from the surveyed starts; procedural tiles open to +y.
                side = self._parallel_approach_side(spec, index, turn)
                longitudinal = rng.uniform(.1, .65) if easy else rng.uniform(.25, 1.4)
                lateral = side * (rng.uniform(.18, .55) if easy else rng.uniform(.5, 1.35))
            else:
                longitudinal = rng.uniform(.65, 1.65) if easy else rng.uniform(1.4, 3.5)
                lateral = rng.uniform(-.09, .09) if easy else rng.choice([-1, 1])*rng.uniform(.12, .42)
            offset = (self.c['front'] - self.c['rear']) / 2
            xy = np.array([bay['x'], bay['y']]) + turn @ [longitudinal-offset, lateral]
            angle = rng.uniform(-3., 3.) if easy else rng.choice([-1, 1])*rng.uniform(5., 18.)
            yaw = bay['yaw'] + math.radians(angle)
            if not procedural and not parallel and (easy or rng.random() < .6):
                # The surveyed narrow bays have much less usable space than the
                # procedural tiles. Sample around an actual approach to that bay.
                anchors = [r['state'] for r in spec['full_starts'] if r['bay_index']==index
                           and r['start_kind']=='ordinary_near_entry_partial']
                if anchors:
                    anchor = anchors[rng.integers(len(anchors))]
                    delta = [rng.uniform(-.09,.15), rng.uniform(-.07,.07)] if easy else [
                        rng.uniform(-.05,.55), rng.choice([-1,1])*rng.uniform(.06,.24)]
                    xy = np.array([anchor['x'],anchor['y']]) + turn @ delta
                    if not easy:
                        positions = np.array([[r['x'],r['y']] for r in anchors])
                        narrow = np.ptp((positions @ turn)[:,0]) < .25
                        angle = rng.choice([-1,1]) * (rng.uniform(4.,8.) if narrow else rng.uniform(4.,16.))
                        yaw = bay['yaw'] + math.radians(angle)
                        if narrow:
                            # Keep the front bumper within the surveyed corridor
                            # while the rear axle begins offset and misaligned.
                            xy = np.array([bay['x'],bay['y']]) + turn @ [
                                rng.uniform(.25,.50)-offset, -1.35*math.sin(math.radians(angle))+rng.uniform(-.06,.06)]
        return dict(stage=3, bay_index=index, start_kind='entry_'+tier, randomize_guard=True,
                    state=dict(x=float(xy[0]), y=float(xy[1]), yaw=wrap(yaw), speed=0.,
                               steer=0., gear=-1 if tier=='easy' else 1))

    def _choose_map(self):
        aux=[e['key']for e in self.entries.values()if e['split']=='train'and e['key']!='main']
        p=float(self.root_config['multimap_training'].get('main_probability',self.catalog['main_probability']))
        if not 0 <= p <= 1:raise ValueError('Invalid main map sampling probability')
        if not aux or self.map_rng.random()<p:return'main'
        return str(self.map_rng.choice(aux))

    def aligned_start_touches_paint(self):
        return bool(self.paint.contact_ids(footprint(self.state,self.c), padding=.015))

    def _rear_recovery_options(self, index):
        bay = self.config['layout']['bays'][index]
        v = self.c
        turn = rotation(bay['yaw'])
        goal = np.array([bay['x'], bay['y']]) - turn @ [(v['front'] - v['rear']) / 2, 0.]
        rng = self.map_rng
        share = float(self.rear_recovery.get('unwind_share', .5))
        dock = float(self.rear_recovery.get('dock_share', 0.))
        aisle_turn = float(self.rear_recovery.get('aisle_turn_share', 0.))
        draw = float(rng.random())
        speed = 0.
        if draw < dock:
            side = float(rng.choice([-1., 1.]))
            if rng.random() < .5:
                # Moving inside parking_pose_ready (mv[55]): immediate brake wins +100, coasting misses stop.
                lateral = side * float(rng.uniform(.10, .225))
                max_lon = math.sqrt(max(.002, .245**2 - lateral**2))
                distance = float(rng.uniform(-min(.05, max_lon), min(.08, max_lon)))
                yaw = bay['yaw'] + math.radians(float(rng.choice([-1., 1.]) * rng.uniform(1.5, 4.7)))
                steer = float(rng.choice([-1., 1.]) * rng.uniform(0., .6) * v['max_steer'])
                speed = -float(rng.uniform(.10, .18))
                gear = -1
            else:
                # Compact/offset final 15-40cm creep into containment (mv[5], mv[78]).
                lateral = side * float(rng.uniform(.02, .21))
                distance = float(rng.uniform(.17, .42))
                yaw = bay['yaw'] + math.radians(float(rng.choice([-1., 1.]) * rng.uniform(.5, 4.6)))
                steer = float(rng.uniform(-.25, .25) * v['max_steer'])
                speed = 0.
                gear = -1
            kind = 'rear_dock_recovery'
        elif draw < dock + share:
            distance = float(rng.uniform(.9, 3.))
            lateral = float(rng.uniform(-.14, .14))
            yaw = bay['yaw'] + math.radians(float(rng.uniform(-6., 6.)))
            steer = float(rng.choice([-1., 1.]) * rng.uniform(.45, .95) * v['max_steer'])
            gear = -1
            kind = 'rear_unwind_recovery'
        elif draw < dock + share + aisle_turn:
            side = float(rng.choice([-1., 1.]))
            if rng.random() < .55:
                # Symmetric +-dyaw medium/upper-middle entry (covers +dyaw blindspot on bay_21/ordinary bays).
                angle_rad = math.radians(float(rng.uniform(8., 25.)))
                distance = float(rng.uniform(1.8, 4.3))
                lateral = float(rng.uniform(-.60, .60))
                steer = float(rng.uniform(-.65, .65) * v['max_steer'])
            else:
                # Aisle-turn bridge (25~68 deg) linking 85~90 deg aisle starts to bay entrance.
                angle_rad = math.radians(float(rng.uniform(25., 68.)))
                distance = float(rng.uniform(3.2, 6.2))
                lateral = float(rng.uniform(-1.80, 1.80))
                steer = float(rng.uniform(-.85, .85) * v['max_steer'])
            yaw = bay['yaw'] + side * angle_rad
            gear = int(rng.choice([-1, 1]))
            kind = 'rear_aisle_turn'
        else:
            side = float(rng.choice([-1., 1.]))
            angle_rad = math.radians(float(rng.uniform(7., 16.)))
            half_bay = bay['width'] / 2 - bay.get('boundary_line_width', .09) / 2
            rear_reach = (v['width'] / 2) * math.cos(angle_rad) + v['rear'] * math.sin(angle_rad)
            target_gap = float(rng.uniform(.045, .105))
            lateral = float(np.clip(side * (half_bay - rear_reach - target_gap), -.45, .45))
            distance = float(rng.uniform(1.6, 3.0))
            yaw = bay['yaw'] - side * angle_rad
            steer = float(rng.choice([-1., 1.]) * rng.uniform(0., .75) * v['max_steer'])
            gear = int(rng.choice([-1, 1]))
            kind = 'rear_line_recovery'
        xy = goal + turn @ [distance, lateral]
        return dict(stage=3, bay_index=index, start_kind=kind, randomize_guard=True,
                    state=dict(x=float(xy[0]), y=float(xy[1]), yaw=wrap(yaw), speed=speed, steer=steer, gear=gear))

    def _parallel_bridge_options(self, index):
        spec = self._read_map(self.current_map)
        bay = self.config['layout']['bays'][index]
        v = self.c
        turn = rotation(bay['yaw'])
        side = self._parallel_approach_side(spec, index, turn)
        offset = (v['front'] - v['rear']) / 2.
        goal = np.array([bay['x'], bay['y']]) - turn @ [offset, 0.]
        spare = max(.35, bay['depth'] - v['front'] - v['rear'])
        rng = self.map_rng
        inf_share = float(self.parallel_bridge.get('inflection_share', .4))
        step_share = float(self.parallel_bridge.get('stepover_share', .35))
        draw = rng.random()
        if draw < inf_share:
            dx = float(rng.uniform(.30, min(1.25, .45 + .65 * spare)))
            dy = float(side * rng.uniform(.16, .55))
            dyaw = float(side * math.radians(rng.uniform(5., 18.)))
            gear = -1 if rng.random() < .75 else 1
            steer = float(rng.uniform(-.6, .6) * v['max_steer'])
            kind = 'parallel_bridge_inflection'
        elif draw < inf_share + step_share:
            max_back = min(.42, .42 * spare)
            max_fwd = min(.55, .48 * spare)
            dx = float(rng.uniform(-max_back, max_fwd))
            dy = float(side * rng.uniform(.18, .52))
            dyaw = float(math.radians(rng.uniform(-8., 8.)))
            gear = int(rng.choice([-1, 1]))
            steer = 0.
            kind = 'parallel_bridge_stepover'
        else:
            dx = float(rng.uniform(-.35, 1.45))
            dy = float(side * rng.uniform(.55, 1.20))
            dyaw = float(math.radians(rng.uniform(-16., 18.)))
            gear = int(rng.choice([-1, 1]))
            steer = 0.
            kind = 'parallel_bridge_entry'
        xy = goal + turn @ [dx, dy]
        return dict(stage=3, bay_index=index, start_kind=kind, randomize_guard=True,
                    state=dict(x=float(xy[0]), y=float(xy[1]), yaw=wrap(bay['yaw'] + dyaw), speed=0., steer=steer, gear=gear))

    def _sample_options(self,index,stage):
        bay=self.config['layout']['bays'][index];v=self.c;turn=rotation(bay['yaw'])
        goal=np.array([bay['x'],bay['y']])-turn@[(v['front']-v['rear'])/2,0.]
        rng=self.map_rng;spec=self._read_map(self.current_map)
        moving_brake=stage==0 and rng.random()<.6
        if stage>=2 and spec['full_starts'] and rng.random()<(.35 if stage==2 else .8):
            rows=[r for r in spec['full_starts']if r['bay_index']==index]
            if rows:
                row=copy.deepcopy(rows[int(rng.integers(len(rows)))]);s=row['state']
                spread=.15 if stage==2 else .5
                s['x']+=float(rng.uniform(-spread,spread));s['y']+=float(rng.uniform(-spread,spread))
                s['yaw']=wrap(s['yaw']+float(rng.uniform(-.08,.08)if stage==2 else rng.uniform(-.2,.2)))
                row.update(randomize_guard=True);return row
        if stage>=2 and spec['layout'].get('map_catalog',{}).get('procedural')and (stage==3 or rng.random()<.5):
            tile=spec['layout']['map_catalog']['tiles'][bay['id']];origin=np.asarray(tile['origin'])
            xy=origin+[float(rng.uniform(-6.,6.)),float(rng.uniform(1.5,tile['aisle_width']-1.2))]
            yaw=float(rng.choice([0.,math.pi]))+float(rng.uniform(-.15,.15))
            kind='full_aisle_outside'
        else:
            distance=float(rng.uniform(.04,.18)if moving_brake else rng.uniform(.08,.8)if stage==0 else
                rng.uniform(.08,1.1)if stage==1 and rng.random()<.7 else rng.uniform(.5,2.8)if stage==1 else rng.uniform(1.5,5.8))
            lateral=float(rng.uniform(-.025,.025)if stage==0 else rng.uniform(-.15,.15)if stage==1 else rng.uniform(-.4,.4))
            yaw=bay['yaw']+float(rng.uniform(-.008,.008)if stage==0 else rng.uniform(-.06,.06)if stage==1 else rng.uniform(-.18,.18))
            xy=goal+turn@[distance,lateral];kind=['partial_finish','partial_correction','partial_entry','partial_entry'][stage]
        return dict(stage=3,bay_index=index,start_kind=kind,randomize_guard=True,
            state=dict(x=float(xy[0]),y=float(xy[1]),yaw=wrap(yaw),speed=-float(rng.uniform(.08,.18))if moving_brake else 0.,
                steer=0.,gear=-1 if stage<2 else int(rng.choice([-1,1]))))

    def reset(self,*,seed=None,options=None):
        if seed is not None or not self.map_seeded:
            self.map_rng=np.random.default_rng((int(seed)if seed is not None else 20261118)+7919*getattr(self,'worker_index',0))
            self.map_seeded=True
        explicit=options is not None and'state'in options
        self._training_episode = False
        if self.pending_stage is not None:
            self.curriculum_stage=self.pending_stage;self.pending_stage=None
        self.training_pool='multimap_'+str(self.curriculum_stage)
        if explicit:
            self.episode_curriculum_stage=int(options.get('curriculum_stage',self.curriculum_stage))
            key=options.get('map_key','main');self._install_map(key)
            result=super().reset(seed=seed,options={k:v for k,v in options.items()if k not in ('map_key','curriculum_stage')})
        else:
            self._install_map(self._choose_map());targets=self._read_map(self.current_map)['target_ids']
            episode_stage=self.curriculum_stage
            rule=self.root_config['multimap_training']
            replay=float(rule.get('previous_stage_replay_probability',0.))if episode_stage else 0.
            preview=float(rule.get('next_stage_probability',0.))if episode_stage<3 else 0.
            if replay or preview:
                draw=self.map_rng.random()
                if draw<replay:episode_stage=int(self.map_rng.integers(episode_stage))
                elif draw<replay+preview:episode_stage+=1
            self.episode_curriculum_stage=episode_stage
            # Independent of map identity: cycle task families across workers.
            groups=[[i for i,b in enumerate(self.config['layout']['bays'])if b['id']in targets and
                (b.get('parking_style')=='parallel'if group==2 else b['id'].startswith('angled_')if group==1 else not b['id'].startswith('angled_')and b.get('parking_style')!='parallel')]
                for group in range(3)]
            if self.exclude_parallel_targets:
                group=(getattr(self,'worker_index',0)+sum(self.map_episode_counts.values()))%2
                ids=groups[group]or[i for i,b in enumerate(self.config['layout']['bays'])
                                    if b['id']in targets and b.get('parking_style')!='parallel']
            else:
                group=(getattr(self,'worker_index',0)+sum(self.map_episode_counts.values()))%3
                ids=groups[group]or[i for i,b in enumerate(self.config['layout']['bays'])if b['id']in targets]
            if self.target_sampling_weights:
                bays_for_weights = self.config['layout']['bays']
                w = np.array([self.target_sampling_weights.get(bays_for_weights[i]['id'], 1.) for i in ids], dtype=float)
                w /= w.sum()
                index = int(self.map_rng.choice(ids, p=w))
            else:
                index=int(self.map_rng.choice(ids))
            use_native_stage = bool(self.entry_mix and episode_stage >= 2 and self.native_stage_probability > 0
                                    and self.map_rng.random() < self.native_stage_probability)
            tier = None if use_native_stage else (self._entry_tier() if self.entry_mix and episode_stage >= 2 else None)
            if tier == 'lower_middle' and self.config['layout']['bays'][index].get('parking_style') == 'parallel':
                tier = 'parallel_aligned'
            recovery_eligible = False if use_native_stage else (tier == 'medium' if tier else episode_stage == 2)
            recovery = self.recovery_starts.get(self.current_map) if group == 2 and recovery_eligible else None
            custom = {}
            store = rule.get(f'editable_{tier}_starts') if tier in EDITABLE_TIERS else None
            if store:
                custom = saved_starts(store).get(self.current_map, {})
            bays = self.config['layout']['bays']
            chosen_pose = custom.get(bays[index]['id'])
            diversity = rule.get('start_diversity')
            perturb = False
            mirror_custom = False
            if diversity and chosen_pose is not None:
                draw = self.map_rng.random()
                if draw < diversity['automatic_probability']:
                    chosen_pose = None
                else:
                    perturb = draw < 1. - diversity['exact_probability']
                    mirror_prob = float(diversity.get('mirror_goal_probability', 0.))
                    if mirror_prob > 0.:
                        mirror_custom = bool(self.map_rng.random() < mirror_prob)
            if custom and recovery:
                recovery = [r for r in recovery if bays[r['bay_index']]['id'] not in custom]
            use_recovery = recovery and self.map_rng.random() < self.recovery_probability
            use_rear_recovery = bool(
                self.rear_recovery and float(self.rear_recovery['probability']) > 0.
                and episode_stage >= 2 and group in (0, 1)
                and self.map_rng.random() < float(self.rear_recovery['probability'])
            )
            rear_recovery_attempts = 96 if (use_rear_recovery and float(self.rear_recovery.get('aisle_turn_share', 0.)) > 0.) else 48
            use_parallel_bridge = bool(
                self.parallel_bridge and float(self.parallel_bridge['probability']) > 0.
                and episode_stage >= 2 and group == 2
                and self.map_rng.random() < float(self.parallel_bridge['probability'])
            )
            replay_bank=self.maneuver_starts.get((self.current_map,index)) if episode_stage>=2 else None
            use_replay=(not use_rear_recovery and not use_parallel_bridge) and replay_bank and self.map_rng.random()<self.maneuver_replay['probability']
            custom_attempts = (20 if mirror_custom else 17) if perturb else (2 if mirror_custom else 1)
            for attempt in range(256):
                mirrored_this_attempt = False
                if use_rear_recovery and attempt < rear_recovery_attempts:
                    row = self._rear_recovery_options(index)
                elif use_parallel_bridge and attempt < 48:
                    row = self._parallel_bridge_options(index)
                elif use_replay and attempt<16:
                    row=copy.deepcopy(replay_bank[int(self.map_rng.integers(len(replay_bank)))])
                    row.pop('map_key')
                    state=row['state'];variation=self.maneuver_replay
                    state['x']+=float(self.map_rng.uniform(-variation['position_m'],variation['position_m']))
                    state['y']+=float(self.map_rng.uniform(-variation['position_m'],variation['position_m']))
                    state['yaw']=wrap(state['yaw']+float(self.map_rng.uniform(-math.radians(variation['yaw_deg']),math.radians(variation['yaw_deg']))))
                elif chosen_pose is not None and attempt < custom_attempts:
                    pose = dict(chosen_pose)
                    if mirror_custom and attempt < (12 if perturb else 1):
                        bay_ref = bays[index]
                        turn_ref = rotation(bay_ref['yaw'])
                        goal_ref = np.array([bay_ref['x'], bay_ref['y']]) - turn_ref @ [(self.c['front'] - self.c['rear']) / 2., 0.]
                        rel_ref = turn_ref.T @ (np.array([pose['x'], pose['y']]) - goal_ref)
                        dyaw_ref = wrap(pose['yaw'] - bay_ref['yaw'])
                        mir_xy = goal_ref + turn_ref @ np.array([rel_ref[0], -rel_ref[1]])
                        pose['x'], pose['y'] = float(mir_xy[0]), float(mir_xy[1])
                        pose['yaw'] = wrap(bay_ref['yaw'] - dyaw_ref)
                        pose['steer'] = -float(pose.get('steer', 0.))
                        mirrored_this_attempt = True
                    if perturb and attempt < (18 if mirror_custom else 16):
                        pose['x'] += float(self.map_rng.uniform(-diversity['position_m'], diversity['position_m']))
                        pose['y'] += float(self.map_rng.uniform(-diversity['position_m'], diversity['position_m']))
                        pose['yaw'] = wrap(pose['yaw'] + float(self.map_rng.uniform(
                            -math.radians(diversity['yaw_deg']), math.radians(diversity['yaw_deg']))))
                    row = medium_options(index, pose, tier)
                elif use_recovery:
                    row = copy.deepcopy(recovery[int(self.map_rng.integers(len(recovery)))])
                    if row['bay_index'] not in groups[2]:
                        raise ValueError('Boundary recovery start must target a parallel training bay')
                    if tier:
                        row['start_kind'] = 'entry_medium_boundary_recovery'
                    state = row['state']
                    state['x'] += float(self.map_rng.uniform(-.05, .05))
                    state['y'] += float(self.map_rng.uniform(-.05, .05))
                    state['yaw'] = wrap(state['yaw'] + float(self.map_rng.uniform(-.025, .025)))
                elif tier:
                    # After repeated geometry rejections, retain the same map,
                    # target and tier using an already validated physical start.
                    bank_tier = f'parallel_aligned_{self.parallel_alignment_level}' if tier == 'parallel_aligned' else tier
                    anchor = self.valid_entry_starts.get((self.current_map,index,bank_tier)) if attempt >= 64 else None
                    row = copy.deepcopy(anchor) if anchor else self._entry_options(index, tier)
                else:
                    row=self._sample_options(index,episode_stage)
                try:
                    result=super().reset(seed=int(self.map_rng.integers(0,2**31-1)),options=row)
                except ValueError as error:
                    if 'Requested start is invalid/colliding/outside'not in str(error):raise
                    continue
                if self.parking_geometry():continue
                synthetic_recovery = row['start_kind'] in (
                    'rear_unwind_recovery', 'rear_line_recovery', 'rear_dock_recovery', 'rear_aisle_turn',
                    'parallel_bridge_inflection', 'parallel_bridge_stepover', 'parallel_bridge_entry',
                )
                if (tier == 'parallel_aligned' or synthetic_recovery) and self.aligned_start_touches_paint():continue
                outside_start = (False if synthetic_recovery
                                 else (tier in ('upper_middle','hard') if tier else (episode_stage==3 or row['start_kind']=='full_aisle_outside')))
                if outside_start and row['start_kind']!='maneuver_replay' and (not row['start_kind'].endswith('_manual') or mirrored_this_attempt) and intersects(footprint(self.state,self.c),box(self.bay)):continue
                if (self.min_other_bay_start_clearance_m and attempt < 192
                        and self.drivable is not None and self.drivable.forbidden_bays
                        and not (row['start_kind'].endswith('_manual') and not perturb and not mirrored_this_attempt)):
                    s = self.drivable.shapely
                    buffered = s.Polygon(footprint(self.state, self.c)).buffer(self.min_other_bay_start_clearance_m)
                    if any(buffered.intersects(region) for _, region in self.drivable.forbidden_bays):
                        continue
                if synthetic_recovery:
                    self.last_action[0] = float(np.clip(self.state.steer / self.c['max_steer'], -1., 1.))
                    if abs(self.state.speed) > 0.:
                        self.last_action[1] = float(np.clip(self.state.speed / self.c['max_speed'], -1., 1.))
                    result = (self.observation(), result[1])
                if self.occupy_parallel_bays_probability > 0. and self.map_rng.random() < self.occupy_parallel_bays_probability:
                    ego_poly = footprint(self.state, self.c)
                    added = False
                    for bi, b in enumerate(self.config['layout']['bays']):
                        if bi == index:
                            continue
                        if b.get('parking_style') == 'parallel' or b['depth'] / max(float(b['width']), 1e-6) >= 2.25:
                            veh = {k: v for k, v in dict(b, kind='vehicle', width=1.85, depth=4.5).items() if k != 'polygon'}
                            vbox = box(veh)
                            if not intersects(ego_poly, vbox):
                                self.obstacle_items.append(veh)
                                self.obstacles.append(vbox)
                                added = True
                    if added:
                        self.obstacle_lower = np.array([p.min(0) for p in self.obstacles]).reshape(-1, 2)
                        self.obstacle_upper = np.array([p.max(0) for p in self.obstacles]).reshape(-1, 2)
                        self.estimate = self.provider.read(self)
                        result = (self.observation(), result[1])
                break
            else:raise RuntimeError(f'No valid multi-map curriculum start: map={self.current_map}, target={self.config["layout"]["bays"][index]["id"]}, sampled_stage={episode_stage}, entry_tier={tier}; no silent fallback')
        self.map_episode_counts[self.current_map]=self.map_episode_counts.get(self.current_map,0)+1
        self._training_episode = not explicit
        self.bay_intrusion_seconds = 0.
        if self.short_shift_rule is not None and not explicit:
            self.actuator.shift_penalty = RepeatedShiftPenalty(**self.short_shift_rule)
        self.bay_entry = None
        self.maneuver_quality = None
        if self.maneuver_quality_rule and not explicit:
            from .maneuver_quality import ManeuverQuality
            self.maneuver_quality = ManeuverQuality(self.maneuver_quality_rule)
        if self.full_entry_credit and not explicit:
            is_parallel = self.bay.get('parking_style') == 'parallel'
            gate_rad = self.parallel_entry_max_angle_rad if is_parallel else self.rear_entry_max_angle_rad
            self.bay_entry = BayEntryProgress(
                box(self.bay), footprint(self.state,self.c), self.full_entry_credit,
                target_yaw=self.bay['yaw'] if gate_rad is not None else None,
                max_entry_angle_rad=gate_rad,
                initial_yaw=self.state.yaw,
            )
        self.reverse_entry = None
        credit = self.root_config['multimap_training'].get('reverse_entry_progress')
        credit_kind = self.start_kind.removesuffix('_manual')
        if credit and not explicit and credit_kind in credit['start_kinds']:
            if self.bay.get('parking_style') == 'parallel' and credit.get('exclude_parallel_bonus', False):
                credit = dict(credit, reward_per_m=0., max_bonus=0., approach_reward_per_m=0., max_approach_bonus=0.)
            self.reverse_entry = ReverseEntryProgress(credit, self.bay, self.goal, self.state.pose())
        obs,info=result;return obs,self._map_info(info)

    # ---- Training-only soft neighbouring-bay intrusion -------------------------------
    # Evaluation (explicit starts) and success geometry are unchanged: neighbouring bays
    # stay hard limits there. During training, a shallow body intrusion into another
    # bay (still inside the surveyed aisle/target envelope) is penalised instead of
    # terminating, so the policy can experience pull-forward/re-reverse corrections.
    def _soft_active(self):
        return bool(self.soft_bay_intrusion and self._training_episode and self.drivable is not None
                    and self.drivable.forbidden_bays)

    def _soft_region(self):
        key = self.drivable
        if self._soft_region_cache is None or self._soft_region_cache[0] is not key:
            s = self.drivable.shapely
            parts = [s.Polygon(p) for p in self.config['layout'].get('aisle_polygons', [])] + [s.Polygon(self.bay['polygon'])]
            # Painted neighbouring bays are drivable ground (parked cars are separate obstacles);
            # how far the body may enter them is bounded by max_depth_m.
            parts += [region for _, region in self.drivable.forbidden_bays
                      if any(b['id'] == _ for b in self.config['layout']['bays'])]
            region = s.union_all(parts)
            from shapely.geometry import shape
            hard = [shape(item['geometry']) for item in self.config['layout'].get('forbidden_regions', [])]
            if hard:
                region = region.difference(s.union_all(hard))
            s.prepare(region)
            self._soft_region_cache = (key, region)
        return self._soft_region_cache[1]

    def bay_intrusion_depth(self, body=None):
        """Maximum penetration (m) of the body into any non-target bay polygon."""
        if self.drivable is None or not self.drivable.forbidden_bays:
            return 0.
        s = self.drivable.shapely
        body = footprint(self.state, self.c) if body is None else np.asarray(body)
        poly = s.Polygon(body)
        depth = 0.
        for _, region in self.drivable.forbidden_bays:
            if not poly.intersects(region):
                continue
            for v in body:
                pt = s.Point(v)
                if region.contains(pt):
                    depth = max(depth, float(region.exterior.distance(pt)))
            for v in np.asarray(region.exterior.coords)[:-1]:
                pt = s.Point(v)
                if poly.contains(pt):
                    depth = max(depth, float(poly.exterior.distance(pt)))
            depth = max(depth, 1e-6)
        return depth

    def _soft_allowed(self, body, padding=0.):
        x0, x1, y0, y1 = self.sim['bounds']
        if np.any(body[:, 0] < x0) or np.any(body[:, 0] > x1) or np.any(body[:, 1] < y0) or np.any(body[:, 1] > y1):
            return False
        s = self.drivable.shapely
        radius = self.drivable.margin + padding
        poly = s.Polygon(body)
        if radius:
            poly = poly.buffer(radius / math.cos(math.pi / 32), quad_segs=8)
        if not s.covers(self._soft_region(), poly):
            return False
        return self.bay_intrusion_depth(body) + padding <= self.soft_bay_intrusion['max_depth_m']

    def _outside(self):
        hard = super()._outside()
        if hard and self._soft_active():
            return not self._soft_allowed(footprint(self.state, self.c))
        return hard

    def _motion_outside(self, body, padding):
        hard = super()._motion_outside(body, padding)
        if hard and self._soft_active():
            return not self._soft_allowed(np.asarray(body), padding)
        return hard

    def _map_info(self,info):
        info.update(map_key=self.current_map,map_split=self.entries[self.current_map]['split'],
            curriculum_stage=self.curriculum_stage,sampled_curriculum_stage=self.episode_curriculum_stage,
            training_pool='multimap_'+str(self.curriculum_stage))
        return info

    def step(self,action):
        quality = self.maneuver_quality
        if quality is not None:
            quality_before = copy.copy(self.state)
            switches_before = self.actuator.switches
            ready_before = self.parking_pose_ready()
        tracker = self.reverse_entry
        shifts = self.actuator.shift_penalty
        if shifts is not None:
            previous_cost = shifts.total_cost
        contact_before = self.line_contact_seconds
        if tracker:
            before = self.state.pose()
            clearance_before = self.drivable.clearance(footprint(self.state,self.c))
            center_before = self.center_metrics.get('center_error_m')
            crossings = self.line_crossings
        elapsed_before = self.elapsed
        obs,reward,term,trunc,info=super().step(action)
        if self._soft_active():
            depth = self.bay_intrusion_depth()
            info['bay_intrusion_depth_m'] = depth
            cost = 0.
            if depth > 0. and info['reason'] != 'success':
                dt = max(0., self.elapsed - elapsed_before)
                self.bay_intrusion_seconds += dt
                rule = self.soft_bay_intrusion
                cost = -(rule['cost_per_s'] + rule['depth_cost_per_m_s'] * depth) * dt
                if self.bay_intrusion_seconds > rule['max_seconds'] and not (term or trunc):
                    term = True; trunc = False; self.done = True
                    info['reason'] = 'out_of_bounds'; info['is_success'] = False
                    penalty = float(self.config['reward']['out_of_bounds'])
                    info['reward_terms']['out_of_bounds'] = info['reward_terms'].get('out_of_bounds', 0.) + penalty
                    reward += penalty
            info['reward_terms']['bay_intrusion'] = cost
            info['bay_intrusion_seconds'] = self.bay_intrusion_seconds
            reward += cost
        if self._training_episode:
            block_rad = (self.misaligned_entry_block_parallel_rad if self.bay.get('parking_style') == 'parallel'
                         else self.misaligned_entry_block_rear_rad)
            if block_rad is not None:
                pos_term = float(info['reward_terms'].get('position', 0.))
                if pos_term > 0. and abs(wrap(self.state.yaw - self.bay['yaw'])) > block_rad and intersects(footprint(self.state, self.c), box(self.bay)):
                    reward -= pos_term
                    info['reward_terms']['position'] = 0.
                    info['reward_terms']['misaligned_position_blocked'] = -pos_term
        if quality is not None:
            from .model import State
            target_body=footprint(State(*self.goal),self.c)
            pose_error=float(np.linalg.norm(footprint(quality_before,self.c)-target_body,axis=1).mean())
            costs = quality.update(quality_before, shifted=self.actuator.switches>switches_before,
                ready_before=ready_before, ready_after=self.parking_pose_ready(), success=info['reason']=='success',pose_error=pose_error)
            info['reward_terms'].update(costs)
            reward += sum(costs.values())
        if shifts is not None:
            cost = shifts.total_cost - previous_cost
            info['reward_terms']['repeated_short_shift'] = -cost
            reward -= cost
        if self.bay_entry is not None:
            clean_step = info['reason'] in ('running','success') and self.line_contact_seconds == contact_before
            bonus = self.bay_entry.update(footprint(self.state,self.c), clean_step, yaw=self.state.yaw)
            info['reward_terms']['target_entry_progress'] = bonus
            reward += bonus
        if tracker:
            clearance = info.get('boundary_clearance_m')
            if clearance is None:
                clearance = self.drivable.clearance(footprint(self.state,self.c))
            clean = (info['reason'] in ('running','success') and self.line_crossings == crossings and not self.line_active
                     and self.estimate.valid)
            bonus, cost = tracker.update(
                before, self.state.pose(), self.state.gear, clearance_before, clearance, clean,
                center_error_before=center_before, center_error_after=info.get('center_error_m'),
            )
            info['reward_terms'].update(reverse_entry_progress=bonus,entry_boundary_approach=cost,
                                        safe_reverse_approach=tracker.approach_bonus)
            reward += bonus+cost+tracker.approach_bonus
        return obs,reward,term,trunc,self._map_info(info)

    def parking_pose_ready(self):
        """Existing success pose geometry, before braking and gear settling."""
        p,a = self.errors()
        margin = self.sim['containment_margin']+self.bay.get('boundary_line_width',0.)/2
        return (self.entry_complete and p<=self.sim['success_position'] and a<=self.sim['success_angle']
                and contained(footprint(self.state,self.c),self.bay,margin))

    def training_snapshot(self):
        result=super().training_snapshot();result.update(map_key=self.current_map,curriculum_stage=self.curriculum_stage,
            sampled_curriculum_stage=self.episode_curriculum_stage)
        audit = (result['digest'],self.map_rng.bit_generator.state,self.map_episode_counts)
        if self.bay_entry is not None:
            audit += (self.bay_entry.best_fraction,)
        if self.maneuver_quality is not None:
            audit += (list(self.maneuver_quality.events),self.maneuver_quality.repeats,self.maneuver_quality.best_error)
        result['digest']=hashlib.sha256(pickle.dumps(audit)).hexdigest()
        return result
