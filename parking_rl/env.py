"""Gymnasium rear parking with full body checks and conservative swept checks."""
import copy
import math
from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import yaml
from .geometry import box, contained, intersects, rotation, wrap
from .model import State, Actuator, footprint, integrate
from .providers import TruthProvider, NoisyProvider, encode, observation_contract,goal_frame_features
from .aisle_starts import sample_aisle_start,valid_aisle_start,valid_start_distance
from .paint import PaintLines
from .centering import Centering
from .action_codec import encoding,decode,validate


def load_config(path):
    with open(path) as f: config=yaml.load(f,Loader=getattr(yaml,'CSafeLoader',yaml.SafeLoader))
    c=config['vehicle'];sim=config['simulation']
    positive=('wheelbase','front','rear','width','max_steer','steer_rate','steer_tau',
              'max_speed','acceleration','deceleration','speed_gain','gear_dwell')
    if any(not math.isfinite(c[k]) or c[k]<=0 for k in positive): raise ValueError('Invalid vehicle configuration')
    if c['front']<c['wheelbase'] or not 0<c['max_steer']<1.4:raise ValueError('Invalid bicycle geometry')
    band=c.get('speed_deadband_mps',0.)
    if not math.isfinite(band) or not 0<=band<c['max_speed']:raise ValueError('Invalid speed deadband')
    if min(sim['dt'],sim['sub_dt'],sim['sweep_resolution'],sim['horizon'])<=0:raise ValueError('Invalid time resolution')
    return config


def _validate_reward_options(config):
    reward=config.get('reward',{})
    block_line=reward.get('block_position_on_line_contact',False)
    if not isinstance(block_line,bool):
        raise ValueError('block_position_on_line_contact must be a boolean')
    clean_bonus=reward.get('clean_success_bonus',0.)
    if isinstance(clean_bonus,bool) or not isinstance(clean_bonus,(int,float)) or not math.isfinite(clean_bonus) or float(clean_bonus)<0:
        raise ValueError('clean_success_bonus must be finite and nonnegative')
    dirty_scale=reward.get('dirty_success_scale',1.)
    if isinstance(dirty_scale,bool) or not isinstance(dirty_scale,(int,float)) or not math.isfinite(dirty_scale) or not 0.<=float(dirty_scale)<=1.:
        raise ValueError('dirty_success_scale must be in [0, 1]')
    hold_w=reward.get('hold_progress_weight',0.)
    if isinstance(hold_w,bool) or not isinstance(hold_w,(int,float)) or not math.isfinite(hold_w) or float(hold_w)<0.:
        raise ValueError('hold_progress_weight must be finite and nonnegative')
    shaping=reward.get('near_bay_pose_shaping')
    if shaping is None:return
    if not isinstance(shaping,dict):
        raise ValueError('near_bay_pose_shaping must be a mapping')
    if not isinstance(shaping.get('exclude_parallel',False),bool):
        raise ValueError('near_bay_pose_shaping.exclude_parallel must be a boolean')
    for key in ('inner_distance_m','outer_distance_m','angle_weight'):
        val=shaping.get(key)
        if isinstance(val,bool) or not isinstance(val,(int,float)) or not math.isfinite(val) or val<0:
            raise ValueError(f'Invalid near_bay_pose_shaping.{key}')
    if float(shaping['outer_distance_m'])<=float(shaping['inner_distance_m']):
        raise ValueError('near_bay_pose_shaping.outer_distance_m must exceed inner_distance_m')
    lat_w=shaping.get('lateral_weight',0.)
    if isinstance(lat_w,bool) or not isinstance(lat_w,(int,float)) or not math.isfinite(lat_w) or lat_w<0:
        raise ValueError('Invalid near_bay_pose_shaping.lateral_weight')
    if float(shaping['angle_weight'])+float(lat_w)<=0:
        raise ValueError('near_bay_pose_shaping requires positive weight')
    max_deg=shaping.get('max_angle_deg',45.)
    if isinstance(max_deg,bool) or not isinstance(max_deg,(int,float)) or not math.isfinite(max_deg) or not 0<float(max_deg)<=180:
        raise ValueError('Invalid near_bay_pose_shaping.max_angle_deg')
    max_lat=shaping.get('max_lateral_m',.8)
    if isinstance(max_lat,bool) or not isinstance(max_lat,(int,float)) or not math.isfinite(max_lat) or float(max_lat)<=0:
        raise ValueError('Invalid near_bay_pose_shaping.max_lateral_m')


class ParkingEnv(gym.Env):
    metadata={'render_modes':['human','rgb_array'],'render_fps':10}

    def __init__(self, config, render_mode=None, provider=None):
        super().__init__()
        self.config=load_config(config) if isinstance(config,(str,Path)) else copy.deepcopy(config)
        _validate_reward_options(self.config)
        self.c=self.config['vehicle'];self.sim=self.config['simulation']
        if self.sim.get('action_speed_scale','vehicle_max') not in ('vehicle_max','command_cap'):
            raise ValueError('Unknown action speed scale')
        cap=self.sim.get('command_speed_cap_mps',self.c['max_speed'])
        if not math.isfinite(cap) or not 0<cap<=self.c['max_speed']:raise ValueError('Invalid actuator command speed cap')
        from .maneuver_speed import validate_profile
        validate_profile(self.config)
        from .idle_reward import validate_idle
        validate_idle(self.config)
        from .maneuver_limits import validate_limits
        validate_limits(self.config)
        profile_keys=('parking_speed_cap_mps','parking_slowdown_distance_m','parking_speed_transition_m')
        if any(key in self.sim for key in profile_keys):
            if not all(key in self.sim for key in profile_keys):raise ValueError('Incomplete parking speed profile')
            parking,distance,transition=[self.sim[key] for key in profile_keys]
            if not all(math.isfinite(x) for x in (parking,distance,transition)) or not 0<parking<=cap or min(distance,transition)<=0:
                raise ValueError('Invalid parking speed profile')
        self.base_bounds=copy.deepcopy(self.sim['bounds'])
        if self.config.get('observation',{}).get('drivable_rays',False) and not self.sim.get('maneuver_drivable',False):
            raise ValueError('Drivable rays require an explicit configured drivable region')
        if render_mode not in (None,'human','rgb_array'):raise ValueError('Unknown render mode')
        self.render_mode=render_mode;self.screen=None;self.clock=None
        self.action_space=spaces.Box(-1.,1.,shape=(2,),dtype=np.float32)
        if encoding(self.config):
            validate(encoding(self.config))
            self.action_space=spaces.MultiDiscrete([len(encoding(self.config)[k]) for k in ('steering','speed')])
        self.observation_schema,names=observation_contract(self.config)
        self.entry_rule=self.sim.get('forward_entry')
        if bool(self.entry_rule)!=bool(self.config.get('observation',{}).get('forward_entry',False)):
            raise ValueError('Forward entry requires matching rule and observable phase')
        if self.entry_rule:
            from .forward_entry import validate_rule
            validate_rule(self.entry_rule)
        self.entry_complete=True
        self.observation_space=spaces.Box(-1.,1.,shape=(len(names),),dtype=np.float32)
        self.metadata=dict(self.metadata,render_fps=1/self.sim['dt'])
        self.observed_paint=np.empty((0,4,2))
        if self.config.get('observation',{}).get('paint_rays',False):
            # Sensor/map input never clips an opening using the hidden reward target.
            map_config=dict(self.config,line_rules=dict(self.config.get('line_rules',{}),enabled=True,exclude_target_entrance=False))
            self.observed_paint=PaintLines(map_config,self.config['layout']['bays'][0]).polygons
        self.provider=provider or (TruthProvider() if self.config['perception']['source']=='truth' else NoisyProvider())
        self.done=True;self.stage=int(self.sim['stage']);self.estimate=None
        self.manual_hud=None
        self.full_map_view=False
        self.drivable=None

    def set_stage(self, stage):
        if not 1<=stage<=5:raise ValueError('Stage must be 1..5')
        self.stage=int(stage)  # takes effect on next reset

    def queue_training_reset(self,values):
        """Stage sampler changes for the next real episode, never mid-manoeuvre."""
        if set(values)-{'direct_ppo','generalization_training'}:raise ValueError('Unsupported queued training setting')
        self._pending_training_reset=copy.deepcopy(values)

    def apply_training_reset(self):
        pending=getattr(self,'_pending_training_reset',None)
        if pending is None:return
        self.config.update(pending);self._pending_training_reset=None
        for name in ('_bucket_groups','_pool_groups','_scenario_groups'):
            if hasattr(self,name):delattr(self,name)

    def training_snapshot(self):
        """Read-only audit of state which must survive a learning boundary."""
        import hashlib,pickle
        keys=('state','actuator','elapsed','steps','hold','last_action','observed_stopped_time',
            'observed_approach_side','previous_error','previous_center_quality','line_active',
            'line_crossings','line_contact_seconds','line_hit_ids','entry_complete','maneuver_monitor',
            'stop_behavior','boundary_near_seconds','alignment_correction','initial_state','_np_random','scenario_cursor',
            'done','goal','bay','episode_stage','start_kind','training_pool','center_metrics')
        values={key:getattr(self,key) for key in keys if hasattr(self,key)}
        result=dict(state=self.state.to_dict(),elapsed=self.elapsed,episode_step=self.steps,
            target_id=self.bay['id'],initial_state=dict(self.initial_state),goal=self.goal.tolist(),
            start_kind=self.start_kind,parking_style=self.bay.get('parking_style','rviz_rear'),
            region_id=self.bay.get('region_id','rviz'),done=self.done,
            digest=hashlib.sha256(pickle.dumps(values)).hexdigest())
        if hasattr(self,'training_pool'):result['training_pool']=self.training_pool
        return result

    def reset(self, *, seed=None, options=None):
        self.apply_training_reset()
        super().reset(seed=seed);options=options or {}
        stage=int(options.get('stage',self.stage));self.episode_stage=stage
        if not 1<=stage<=5:raise ValueError('Stage must be 1..5')
        mode=options.get('start_mode',self.sim.get('start_mode','curriculum'))
        if mode not in ('curriculum','aisle','mixed_aisle'):raise ValueError('Unknown start mode')
        if 'state' in options:self.start_kind=options.get('start_kind','explicit')
        elif mode=='mixed_aisle':
            probability=float(self.sim.get('aisle_probability',.7))
            if not 0<=probability<=1:raise ValueError('aisle_probability must be in [0,1]')
            self.start_kind='aisle' if self.np_random.random()<probability else 'curriculum'
        else:self.start_kind=mode
        bays=self.config['layout']['bays']
        retention=mode=='mixed_aisle' and self.start_kind=='curriculum' and 'state' not in options
        target_ids=self.sim.get('aisle_start',{}).get('target_ids') if self.start_kind=='aisle' else None
        if target_ids is not None:
            eligible=[i for i,b in enumerate(bays) if str(b['id']) in target_ids]
            if not eligible or len(eligible)!=len(set(target_ids)):raise ValueError('Unknown or empty aisle target IDs')
            weights=self.sim.get('aisle_start',{}).get('target_weights')
            if weights:
                probabilities=np.array([weights.get(str(bays[i]['id']),1.) for i in eligible],float)
                if not np.isfinite(probabilities).all() or np.any(probabilities<=0):raise ValueError('Invalid target weights')
                default_index=int(self.np_random.choice(eligible,p=probabilities/probabilities.sum()))
            else:default_index=int(self.np_random.choice(eligible))
        else:
            default_index=int(self.sim['retention_bay_index']) if retention and 'retention_bay_index' in self.sim else self.np_random.integers(len(bays)) if stage>=3 or self.start_kind=='aisle' else 0
        index=int(options.get('bay_index',default_index))
        sample_stage=int(self.sim.get('retention_stage',stage)) if retention else stage
        if retention and self.sim.get('retention_stages'):
            sample_stage=int(self.np_random.choice(self.sim['retention_stages']))
            if sample_stage not in range(1,6):raise ValueError('Invalid retention stage')
        self.bay=copy.deepcopy(bays[index])
        if self.start_kind=='aisle' and 'state' not in options:
            from .aisle_starts import select_approach
            select_approach(self.np_random,self.bay,self.config)
        self.sim['bounds']=copy.deepcopy(self.bay.get('episode_bounds',self.base_bounds))
        self.paint=PaintLines(self.config,self.bay)
        self.centering=Centering(self.config,self.bay)
        self.line_active=False;self.line_crossings=0;self.line_contact_seconds=0.;self.line_hit_ids=[]
        self.goal=np.r_[np.array([self.bay['x'],self.bay['y']])-
                        rotation(self.bay['yaw'])@np.array([(self.c['front']-self.c['rear'])/2,0.]),self.bay['yaw']]
        self.drivable=None
        if self.sim.get('maneuver_drivable',False):
            from .drivable import DrivableRegion
            self.drivable=DrivableRegion(self.config,self.bay)
        self.obstacle_items=[copy.deepcopy(o) for o in self.config['layout']['obstacles'] if o.get('stage',1)<=stage
                             and (o.get('region_id') is None or o['region_id']==self.bay.get('region_id'))]
        if stage>=4:
            for i,bay in enumerate(bays):
                if i!=index:self.obstacle_items.append({k:v for k,v in dict(bay,kind='vehicle',width=1.85,depth=4.5).items() if k!='polygon'})
        self.obstacles=[box(o) for o in self.obstacle_items]
        self.obstacle_lower=np.array([p.min(0) for p in self.obstacles]).reshape(-1,2)
        self.obstacle_upper=np.array([p.max(0) for p in self.obstacles]).reshape(-1,2)
        self.actuator=Actuator(self.c);self.elapsed=0.;self.steps=0;self.hold=0.;self.done=False
        self.last_action=np.zeros(2,np.float32);self.observed_stopped_time=0.
        self.idle_seconds=0.
        self.observed_approach_side=0.
        curriculum_band=None if options.get('parallel_full_start',False) else self.sim.get('parallel_curriculum_band')
        outside_parallel=bool(self.sim.get('parallel_start_outside',False) and self.bay.get('parking_style')=='parallel')
        if outside_parallel and curriculum_band:
            raise ValueError('Outside-only parallel starts cannot use an internal curriculum bank')
        bank=self.bay.get('curriculum_starts',{}).get(curriculum_band,[]) if curriculum_band else []
        if self.bay.get('parking_style')=='parallel' and curriculum_band and 'state' not in options:
            if not bank:raise ValueError(f'Missing parallel curriculum starts for {curriculum_band}')
            self.start_kind='parallel_curriculum'
        for attempt in range(500):
            if 'state' in options:
                self.state=State(**options['state'])
            elif self.start_kind=='parallel_curriculum':
                self.state=State(**bank[int(self.np_random.integers(len(bank)))]['state'])
            elif self.start_kind=='aisle':
                self.state=sample_aisle_start(self.np_random,self.bay,self.config)
            else:
                lateral=self.np_random.uniform(-.08,.08) if sample_stage==1 else self.np_random.uniform(-.5,.5)
                forward=self.np_random.uniform(1.,2.) if sample_stage==1 else self.np_random.uniform(2.,4.)
                xy=self.goal[:2]+rotation(self.goal[2])@np.array([forward,lateral])
                yaw=self.goal[2]+self.np_random.uniform(-.02,.02) if sample_stage==1 else self.goal[2]+self.np_random.uniform(-.25,.25)
                if sample_stage==5:
                    xy=np.array([4.6,self.bay['y']+self.np_random.uniform(-1.,1.)])
                    yaw=self.goal[2]+self.np_random.choice([-1,1])*math.pi/2+self.np_random.uniform(-.1,.1)
                initial_gear=int(self.sim.get('initial_gear',1))
                if initial_gear not in (-1,1):raise ValueError('initial_gear must be -1 or +1')
                self.state=State(float(xy[0]),float(xy[1]),wrap(float(yaw)),gear=initial_gear)
            vals=list(self.state.to_dict().values())
            valid=(np.isfinite(vals).all() and self.state.gear in (-1,1)
                   and abs(self.state.speed)<=self.c['max_speed'] and abs(self.state.steer)<=self.c['max_steer'])
            if valid and outside_parallel:
                valid=valid_aisle_start(self.state,self.config)
            if valid and not self._collision() and not self._outside():
                if self.start_kind!='aisle':break
                if valid_aisle_start(self.state,self.config):
                    # Explicit validation/replay states retain their own distribution.
                    # Random starts must satisfy the requested distance, never fall back.
                    if 'state' in options or valid_start_distance(self.state,self.bay,self.config):break
            if 'state' in options:raise ValueError('Requested start is invalid/colliding/outside')
        else:raise RuntimeError('No valid start after 500 attempts; inspect layout')
        self.entry_complete=not bool(self.entry_rule)
        if self.entry_rule:
            if self.state.gear!=1 or abs(self.state.speed)>self.sim['success_speed']:
                raise ValueError('Forward entry must start stopped in D')
            if self.entry_progress()>=self.entry_rule['inside_m'] or self.entry_heading_cos()<=0:
                raise ValueError('Forward entry must start before the gate, facing inward')
        self.provider.reset(self);self.estimate=self.provider.read(self)
        self.center_metrics=self.centering.measure(footprint(self.state,self.c))
        self.previous_center_quality=self.center_metrics['center_quality']
        self.previous_error=self.errors();self.initial_state=self.state.to_dict()
        self.maneuver_monitor=None
        if self.config.get('training_maneuver_limits'):
            from .maneuver_limits import ManeuverMonitor
            self.maneuver_monitor=ManeuverMonitor(self.config['training_maneuver_limits'],self.bay['id'],
                self.goal,footprint(self.state,self.c),*self.previous_error)
        info=self.info('running',{})
        if self.render_mode=='human':self.render()
        return self.observation(),info

    def observation(self):
        history=np.r_[self.last_action,min(1.,self.observed_stopped_time/5.)] if self.config.get('observation',{}).get('control_history',False) else None
        side=None
        if self.config.get('observation',{}).get('goal_frame_features',False):
            if self.observed_approach_side==0 and self.estimate.valid:
                plain=encode(self.estimate,self.c,self.sim['bounds'])
                self.observed_approach_side=1. if goal_frame_features(plain)[1]>=0 else -1.
            side=self.observed_approach_side
        values=encode(self.estimate,self.c,self.sim['bounds'],history,side)
        if self.entry_rule:
            # Phase is observable; pose comes from the same provider as the other inputs.
            state=self.estimate.vehicle
            delta=wrap(self.entry_rule['yaw']-state.yaw)
            progress=self.entry_progress(state)
            extra=[float(not self.entry_complete),
                   (self.entry_rule['inside_m']-progress)/12.,math.sin(delta),math.cos(delta)]
            values=np.r_[values,np.clip(extra,-1.,1.)].astype(np.float32)
        if values.shape!=self.observation_space.shape:raise ValueError('Provider does not match observation contract')
        return values

    def entry_progress(self,state=None):
        state=self.state if state is None else state
        direction=np.array([math.cos(self.entry_rule['yaw']),math.sin(self.entry_rule['yaw'])])
        return float((state.pose()[:2]-self.entry_rule['xy'])@direction)

    def entry_heading_cos(self):
        return math.cos(wrap(self.state.yaw-self.entry_rule['yaw']))

    def errors(self):
        return float(np.linalg.norm(self.state.pose()[:2]-self.goal[:2])),abs(wrap(self.state.yaw-self.goal[2]))

    def _near_bay_potential(self):
        rule=self.config['reward'].get('near_bay_pose_shaping')
        if not rule:return 0.
        if rule.get('exclude_parallel',False) and self.bay.get('parking_style')=='parallel':
            return 0.
        local=(self.state.pose()[:2]-self.goal[:2])@rotation(self.goal[2])
        dist=float(np.linalg.norm(local))
        outer=float(rule['outer_distance_m'])
        if dist>=outer:return 0.
        inner=float(rule['inner_distance_m'])
        gate=1. if dist<=inner else (outer-dist)/(outer-inner)
        angle=min(abs(wrap(self.state.yaw-self.goal[2])),math.radians(float(rule.get('max_angle_deg',45.))))
        lateral=min(abs(float(local[1])),float(rule.get('max_lateral_m',.8)))
        cost=float(rule['angle_weight'])*angle+float(rule.get('lateral_weight',0.))*lateral
        return -gate*cost

    def _collision(self, padding=0.):
        poly=footprint(self.state,self.c)
        if not self.obstacles:return False
        nearby=np.all((self.obstacle_upper>=poly.min(0)-padding)&(self.obstacle_lower<=poly.max(0)+padding),axis=1)
        return any(intersects(poly,self.obstacles[i],padding) for i in np.flatnonzero(nearby))

    def _outside(self):
        p=footprint(self.state,self.c);x0,x1,y0,y1=self.sim['bounds']
        return bool(np.any(p[:,0]<x0) or np.any(p[:,0]>x1) or np.any(p[:,1]<y0) or np.any(p[:,1]>y1)
                    or self.drivable is not None and not self.drivable.covers(p))

    def _motion_outside(self,body,padding):
        return self.drivable is not None and not self.drivable.covers(body,padding=padding)

    def kinematic_wheelbase(self):
        return self.c['wheelbase']

    def parking_geometry(self):
        p,a=self.errors()
        # RViz publishes paint centerlines: reserve half the actual line width
        # before applying the configured body-to-paint clearance.
        margin=self.sim['containment_margin']+self.bay.get('boundary_line_width',0.)/2
        return (self.entry_complete and contained(footprint(self.state,self.c),self.bay,margin)
                and p<=self.sim['success_position'] and a<=self.sim['success_angle']
                and abs(self.state.speed)<=self.sim['success_speed'])

    def success_geometry(self):
        return self.parking_geometry() and self.state.gear==-1

    def command_speed_cap(self,target_steer=None):
        if self.sim.get('maneuver_speed_profile') is not None:
            from .maneuver_speed import maneuver_cap
            distance=float(np.linalg.norm(self.estimate.goal[:2]-self.estimate.vehicle.pose()[:2]))
            return float(maneuver_cap(self.config,distance,self.estimate.vehicle.steer,target_steer))
        cap=self.sim.get('command_speed_cap_mps',self.c['max_speed'])
        parking=self.sim.get('parking_speed_cap_mps')
        if parking is None:return cap
        # Use the same measured target/vehicle pose supplied to PPO.
        distance=float(np.linalg.norm(self.estimate.goal[:2]-self.estimate.vehicle.pose()[:2]))
        fraction=float(np.clip((distance-self.sim['parking_slowdown_distance_m'])/
                               self.sim['parking_speed_transition_m'],0.,1.))
        return parking+(cap-parking)*fraction

    def command_targets(self,action):
        """Shared trained action decoding/scaling for simulation and live PPO."""
        a=np.asarray(decode(self.config,action),float)
        if a.shape!=(2,) or not np.isfinite(a).all():raise ValueError('Action must be finite shape (2,)')
        target_steer=float(np.clip(a[0],-1.,1.)*self.c['max_steer'])
        cap=self.command_speed_cap(target_steer)
        scale=cap if self.sim.get('action_speed_scale')=='command_cap' else self.c['max_speed']
        a=np.clip(a,-1.,1.);target_steer=float(a[0]*self.c['max_steer']);target_speed=float(a[1]*scale)
        target_speed=float(np.clip(target_speed,-cap,cap))
        return a,target_steer,target_speed

    def step(self, action):
        if self.done:raise RuntimeError('Episode ended; call reset before step')
        a,target_steer,target_speed=self.command_targets(action)
        invalid=not self.estimate.valid
        if invalid: target_speed=0.;target_steer=self.state.steer
        entry_pending=bool(self.entry_rule and not self.entry_complete)
        started_in_entry=entry_pending
        entry_before=self.entry_progress() if entry_pending else 0.
        # Reject an invalid manoeuvre before applying reverse torque or shifting.
        # Steering/speed are still selected by PPO, never supplied by a path follower.
        entry_violation=entry_pending and target_speed<-.01
        if entry_violation:
            self.steps+=1;self.done=True
            keys=('position','angle','time','steering','gear','success','collision','out_of_bounds',
                  'line_contact','line_entry','center_progress','centered_success','entry_progress','entry_violation')
            terms=dict.fromkeys(keys,0.)
            if self.config['reward'].get('near_bay_pose_shaping'):terms['near_bay_pose']=0.
            if self.config['reward'].get('hold_progress_weight',0.)!=0.:terms['hold_progress']=0.
            terms['entry_violation']=self.entry_rule['violation_penalty']
            info=self.info('forward_entry_violation',terms);info['safety_stop']=invalid
            if self.render_mode=='human':self.render()
            return self.observation(),float(sum(terms.values())),True,False,info
        near_bay_before=self._near_bay_potential() if self.config['reward'].get('near_bay_pose_shaping') else 0.
        previous_hold=self.hold
        switches=self.actuator.switches;old_steer=self.state.steer;previous_elapsed=self.elapsed
        # Upper bound on ANY body point speed; conservative endpoint expansion
        # covers inter-sample movement, including arbitrarily thin obstacles.
        radius=math.hypot(max(self.c['front'],self.c['rear']),self.c['width']/2)
        max_corner_speed=self.c['max_speed']*(1+radius*math.tan(self.c['max_steer'])/self.kinematic_wheelbase())
        n=math.ceil(self.sim['dt']/min(self.sim['sub_dt'],self.sim['sweep_resolution']/max_corner_speed))
        dt=self.sim['dt']/n;collision=False;outside=False
        line_seconds=0.;line_entries=0;line_hits=set()
        for _ in range(n):
            speed,steer=self.actuator.update(self.state,target_steer,target_speed,dt)
            movement=abs(speed)*dt*(1+radius*abs(math.tan(steer))/self.c['wheelbase'])
            collision=self._collision(padding=movement) if self.obstacles else False
            if collision: break
            if self._motion_outside(footprint(self.state,self.c),movement):
                outside=True;break
            # Bound every body's inter-sample movement, including crossing thin paint.
            hits=self.paint.contact_ids(footprint(self.state,self.c),padding=movement)
            integrate(self.state,speed,steer,dt,self.kinematic_wheelbase())
            self.elapsed+=dt
            if entry_pending:
                if self.entry_heading_cos()<=0 or speed<-.01:
                    entry_violation=True
                elif self.entry_progress()>=self.entry_rule['inside_m']:
                    self.entry_complete=True;entry_pending=False
            hits.extend(self.paint.contact_ids(footprint(self.state,self.c)))
            touching=bool(hits)
            if touching:
                line_seconds+=dt;line_hits.update(hits)
                if not self.line_active:line_entries+=1
            self.line_active=touching
            collision=self._collision();outside=self._outside()
            self.hold=self.hold+dt if self.success_geometry() and not collision and not outside else 0.
            if collision or outside or entry_violation or self.hold+1e-9>=self.sim['success_hold']:break
        self.steps+=1
        self.line_contact_seconds+=line_seconds;self.line_crossings+=line_entries
        self.line_hit_ids=sorted(line_hits)
        success=self.hold+1e-9>=self.sim['success_hold'] and not collision and not outside and not entry_violation
        terminated=bool(success or collision or outside or entry_violation)
        truncated=bool(not terminated and self.elapsed+1e-9>=self.sim['horizon'])
        reason='success' if success else 'collision' if collision else 'out_of_bounds' if outside else 'forward_entry_violation' if entry_violation else 'timeout' if truncated else 'running'
        p,angle=self.errors();previous_p,previous_a=self.previous_error;r=self.config['reward']
        excursion=None
        if self.maneuver_monitor is not None:
            excursion=self.maneuver_monitor.update(footprint(self.state,self.c),p,angle,
                self.elapsed-previous_elapsed,eligible=not invalid and not terminated)
            if excursion.departure and not terminated:
                terminated=True;truncated=False;reason='maneuver_departure'
        self.center_metrics=self.centering.measure(footprint(self.state,self.c))
        quality=self.center_metrics['center_quality']
        # Signed differences telescope; oscillations cannot accumulate progress.
        pos_term=r['position_progress']*(previous_p-p)
        if r.get('block_position_on_line_contact',False) and (line_seconds>0. or line_entries>0) and pos_term>0.:
            pos_term=0.
        clean_ep=(self.line_crossings==0 and self.line_contact_seconds<=0.)
        dirty_scale=1. if clean_ep else float(r.get('dirty_success_scale',1.))
        clean_bonus=float(r.get('clean_success_bonus',0.)) if clean_ep else 0.
        terms=dict(position=pos_term,angle=r['angle_progress']*(previous_a-angle),
                   time=r['time']*self.sim['dt'],steering=r['steering_change']*abs(self.state.steer-old_steer),
                   gear=r['gear_change']*(self.actuator.switches-switches),
                   success=(r['success']*dirty_scale+clean_bonus)*success,collision=r['collision']*collision,
                   out_of_bounds=r['out_of_bounds']*outside,
                   line_contact=r.get('line_contact',0.)*line_seconds,
                   line_entry=r.get('line_entry',0.)*line_entries,
                   center_progress=r.get('center_progress',0.)*(quality-self.previous_center_quality),
                   centered_success=r.get('centered_success',0.)*dirty_scale*quality*success)
        if r.get('near_bay_pose_shaping'):
            terms['near_bay_pose']=0. if (self.entry_rule and started_in_entry) else (self._near_bay_potential()-near_bay_before)
        if r.get('hold_progress_weight',0.)!=0.:
            terms['hold_progress']=float(r['hold_progress_weight'])*(self.hold-previous_hold)
        if excursion is not None:
            terms['maneuver_excursion']=excursion.penalty
            terms['maneuver_departure']=self.config['training_maneuver_limits']['termination_penalty']*excursion.departure
        if r.get('idle',0.)!=0.:
            from .idle_reward import idle_cost
            self.idle_seconds,terms['idle']=idle_cost(self.idle_seconds,self.elapsed-previous_elapsed,
                stopped=abs(self.state.speed)<=self.c['gear_stop_speed'],
                zero_command=abs(target_speed)<=self.c.get('speed_deadband_mps',0.),
                eligible=not invalid and not self.success_geometry(),rate=r['idle'],
                grace=self.sim.get('idle_grace_s',3.))
        if self.entry_rule:
            # Entry progress replaces bay-distance shaping until the gate is crossed.
            was_pending=started_in_entry
            terms['entry_progress']=self.entry_rule['progress_reward']*(self.entry_progress()-entry_before) if was_pending else 0.
            terms['entry_violation']=self.entry_rule['violation_penalty']*entry_violation
            if was_pending:
                terms['position']=0.;terms['angle']=0.;terms['center_progress']=0.
        self.previous_center_quality=quality
        self.previous_error=(p,angle);self.done=terminated or truncated
        self.estimate=self.provider.read(self)
        self.last_action=np.array([target_steer/self.c['max_steer'],target_speed/self.c['max_speed']],np.float32)
        self.observed_stopped_time=(self.observed_stopped_time+self.elapsed-previous_elapsed
                                    if abs(self.estimate.vehicle.speed)<=self.c['gear_stop_speed'] else 0.)
        info=self.info(reason,terms);info['safety_stop']=invalid
        if self.render_mode=='human':self.render()
        return self.observation(),float(sum(terms.values())),terminated,truncated,info

    def info(self, reason, terms):
        p,a=self.errors()
        result=dict(reason=reason,is_success=reason=='success',position_error=p,angle_error=a,
                    elapsed=self.elapsed,gear_switches=self.actuator.switches,reward_terms=terms,
                    line_touched=bool(self.line_hit_ids),line_hit_ids=list(self.line_hit_ids),
                    line_contact_seconds=self.line_contact_seconds,line_crossings=self.line_crossings,
                    **self.center_metrics,
                    state=self.state.to_dict(),goal=self.goal.tolist(),stage=self.episode_stage,
                    schema=self.observation_schema,target_valid=bool(self.estimate.valid),target_visible=bool(self.estimate.visible),
                    target_age=float(self.estimate.age),start_kind=self.start_kind,
                    parking_style=self.bay.get('parking_style','rviz_rear'),region_id=self.bay.get('region_id','rviz'),
                    target_id=str(self.bay['id']),episode_step=self.steps,initial_state=dict(self.initial_state) if hasattr(self,'initial_state') else self.state.to_dict())
        if self.entry_rule:
            result.update(entry_complete=self.entry_complete,entry_progress_m=self.entry_progress(),
                          maneuver_phase='parking' if self.entry_complete else 'forward_entry')
        if getattr(self,'maneuver_monitor',None) is not None:
            status=self.maneuver_monitor.status
            result.update(maneuver_excess_m=status.excess_m,maneuver_outside_s=status.outside_s,
                          maneuver_no_progress_s=status.no_progress_s)
        return result

    def render(self):
        import pygame
        if self.screen is None:
            if self.render_mode=='human':pygame.display.init();self.screen=pygame.display.set_mode((960,800));self.clock=pygame.time.Clock()
            else:self.screen=pygame.Surface((960,800))
        self.screen.fill((28,34,40));layout=self.config['layout'];paint=layout.get('paint_lines',[])
        x0,x1,y0,y1=self.sim['bounds']
        if paint:
            if self.full_map_view:
                p=np.concatenate([np.asarray(line['points']) for line in paint]+[footprint(self.state,self.c)])
                x0,y0=p.min(0)-2.;x1,y1=p.max(0)+2.
            else:
                center=(np.array([self.bay['x'],self.bay['y']])+self.state.pose()[:2])/2
                extent=np.maximum(layout.get('render_near_half_extent',[9.,7.]),
                                  np.abs(self.state.pose()[:2]-center)+[3.,3.])
                if self.bay.get('parking_style')=='parallel':
                    cars=[box(o) for o in self.obstacle_items if o.get('kind')=='vehicle']
                    if layout.get('map_catalog',{}).get('procedural'):
                        cars=[car for car in cars if np.linalg.norm(car.mean(0)-center)<20.]
                    if cars:extent=np.maximum(extent,np.max(np.abs(np.concatenate(cars)-center),axis=0)+2.)
                x0,y0=center-extent;x1,y1=center+extent
        scale=min(900/(x1-x0),(550 if paint else 730)/(y1-y0))
        def pixels(poly):return [(int(480+(x-(x0+x1)/2)*scale),int(410-(y-(y0+y1)/2)*scale)) for x,y in poly]
        if paint:
            self.screen.set_clip(pygame.Rect(0,130,960,565))
            for index,line in enumerate(paint):
                color=(240,240,240) if line['kind']=='parking_paint' else (255,190,65)
                if index in self.line_hit_ids:color=(255,80,80)
                pygame.draw.line(self.screen,color,*pixels(line['points']),max(1,round(line['width']*scale)))
            pygame.draw.polygon(self.screen,(80,230,120),pixels(box(self.bay)),1)
        else:
            for b in layout['bays']:
                pygame.draw.polygon(self.screen,(80,200,120) if b['id']==self.bay['id'] else (100,110,120),pixels(box(b)),2)
        for o in self.obstacle_items:
            color={'wall':(120,130,140),'pillar':(230,150,70),'vehicle':(150,80,80)}.get(o['kind'],(120,120,120))
            pygame.draw.polygon(self.screen,color,pixels(box(o)))
        pygame.draw.polygon(self.screen,(80,160,250),pixels(footprint(self.state,self.c)))
        pygame.draw.circle(self.screen,(250,230,80),pixels([self.state.pose()[:2]])[0],4)
        front=self.state.pose()[:2]+rotation(self.state.yaw)@np.array([self.c['front'],0])
        pygame.draw.line(self.screen,(255,255,255),pixels([self.state.pose()[:2]])[0],pixels([front])[0],3)
        pygame.draw.circle(self.screen,(240,110,200),pixels([self.goal[:2]])[0],5,1)
        self.screen.set_clip(None)
        if not pygame.font.get_init():pygame.font.init()
        font=pygame.font.Font(None,26)
        text=f'Stage {self.episode_stage} / {self.start_kind} | v={self.state.speed:+.2f} m/s | steer={math.degrees(self.state.steer):+.1f} deg | gear={self.state.gear:+d} | {self.elapsed:.1f}s'
        self.screen.blit(font.render(text,True,(240,240,240)),(15,15))
        dimensions=f"Target {self.bay['id']} | width {self.bay['width']:.2f}m x depth {self.bay['depth']:.2f}m"
        if 'parking_speed_cap_mps' in self.sim or 'maneuver_speed_profile' in self.sim:
            dimensions+=f' | cap {self.command_speed_cap()*3.6:.2f}km/h'
        if self.entry_rule:
            phase='PARKING (reverse allowed)' if self.entry_complete else 'FORWARD ENTRY (D only)'
            dimensions+=f" | {phase} {self.entry_progress():.1f}/{self.entry_rule['inside_m']:.1f}m"
        if hasattr(self,'initial_state'):
            start_distance=np.linalg.norm(np.array([self.initial_state['x'],self.initial_state['y']])-self.goal[:2])
            dimensions+=f' | start goal {start_distance:.2f}m'
        self.screen.blit(font.render(dimensions,True,(160,220,245)),(15,78))
        if self.config.get('line_rules',{}).get('enabled',False):
            caption=f'Paint contact: {self.line_contact_seconds:.2f}s | entries: {self.line_crossings}'
            if self.line_hit_ids:caption+=' | LINE PENALTY'
            if self.centering.enabled:caption+=f" | center error {self.center_metrics['center_error_m']:.3f}m"
            self.screen.blit(font.render(caption,True,(255,100,100) if self.line_hit_ids else (220,220,230)),(15,47))
        clearance=self.bay.get('centered_clearance')
        if clearance:
            caption=f"Car {self.c['width']:.2f} x {self.c['front']+self.c['rear']:.2f}m | centered min gap: sides {clearance['minimum_side_clearance_m']:.2f}m / ends {clearance['minimum_end_clearance_m']:.2f}m"
            self.screen.blit(font.render(caption,True,(220,220,220)),(15,104))
        if self.manual_hud is not None:
            reason=self.manual_hud['reason']
            label={'success':'SUCCESS - parked! R: retry / ESC: save & quit',
                   'collision':'COLLISION - R: retry / ESC: save & quit',
                   'timeout':'TIME LIMIT - R: retry / ESC: save & quit',
                   'out_of_bounds':'OUT OF BOUNDS - R: retry / ESC: save & quit'}.get(reason)
            if label is None:
                label='PAUSED - P: resume' if self.manual_hud['paused'] else 'Drive into the green bay and stop. R: restart / P: pause'
            color=(100,245,140) if reason=='success' else (255,200,110) if self.done else (220,220,230)
            self.screen.blit(font.render(label,True,color),(15,47))
            controls=['UP: Forward   DOWN: Reverse   LEFT/RIGHT: Steer   SPACE: Stop',
                      'R: Retry   N: New start   P: Pause   TAB: Bay   M: Map   ESC: Save & Quit',
                      'Blue: Car   Green: Bay   Yellow: Rear axle   Pink: Goal']
            for i,line in enumerate(controls):
                self.screen.blit(font.render(line,True,(220,225,235)),(15,710+i*27))
        if self.render_mode=='human':pygame.display.flip();self.clock.tick(self.metadata['render_fps'])
        return np.transpose(pygame.surfarray.array3d(self.screen),(1,0,2))

    def close(self):
        if self.screen is not None and self.render_mode=='human':
            import pygame
            pygame.display.quit()
        self.screen=None
