"""Explicit synthetic parallel layouts and a stopped-steering two-arc demonstrator.

No MORAI geometry is inferred. The reference uses the same numerical goal/vehicle
observation as the policy; physical simulation checks every generated trajectory.
"""
import copy
import math
from pathlib import Path
import numpy as np
import yaml
from .geometry import rotation,rectangle,wrap


def parallel_region(identifier,origin,yaw,side=1.,depth=6.2,width=2.45):
    if not all(math.isfinite(v) and v>0 for v in (depth,width)):
        raise ValueError('Parallel slot dimensions must be finite and positive')
    turn=rotation(yaw);origin=np.array(origin,float)
    def point(xy):return (np.asarray(xy)@turn.T+origin).tolist()
    def polygon(x,y,length,breadth):return (rectangle(x,y,0,length/2,length/2,breadth)@turn.T+origin).tolist()
    road=polygon(0,side*(width/2+3.),36.,6.)
    bounds_points=np.array(polygon(0,side*2.5,38.,12.))
    lo=bounds_points.min(0);hi=bounds_points.max(0);bounds=[float(lo[0]),float(hi[0]),float(lo[1]),float(hi[1])]
    bay=dict(id=identifier,x=float(origin[0]),y=float(origin[1]),yaw=yaw,width=width,depth=depth,
        polygon=polygon(0,0,depth,width),entrance_edge=0 if side>0 else 2,centering_edges=[0,2],boundary_line_width=.09,
        source='SYNTHETIC_PARALLEL_EXAMPLE_NOT_MORAI_MEASURED',occupancy='SYNTHETIC_FREE_TARGET',
        parking_style='parallel',road_side=side,region_id=identifier,episode_bounds=bounds,
        start_rules=dict(forward_offset_m=[9.,10.8],road_offset_m=[2.6,3.],heading_jitter_rad=0.,
                         goal_distance_m=[9.5,11.5],min_entrance_body_gap_m=.15))
    neighbors=[];obstacles=[];paint=[]
    for sign in (-1,1):
        center=sign*(depth/2+2.45+.15);xy=point([center,0])
        neighbors.append(dict(id=identifier+f'_neighbor_{sign}',x=xy[0],y=xy[1],yaw=yaw,width=width,depth=4.9,
                              polygon=polygon(center,0,4.9,width),source=bay['source'],region_id=identifier))
        obstacles.append(dict(x=xy[0],y=xy[1],yaw=yaw,width=1.82,depth=4.47,kind='vehicle',stage=1,region_id=identifier,
                              source='SYNTHETIC_PARKED_VEHICLE'))
    curb=point([0,-side*(width/2+.18)])
    obstacles.append(dict(x=curb[0],y=curb[1],yaw=yaw,width=.16,depth=35.,kind='wall',stage=1,
                          region_id=identifier,source='SYNTHETIC_CURB_BOUNDARY'))
    for item in [bay,*neighbors]:
        p=np.array(item['polygon'])
        for i in range(4):
            if i==bay['entrance_edge']:continue  # Explicit U markings open to the road.
            paint.append(dict(points=[p[i].tolist(),p[(i+1)%4].tolist()],width=.09,kind='parking_paint'))
    return dict(bay=bay,neighbors=neighbors,obstacles=obstacles,paint=paint,road=road)


def build_config(source,slot_depth=6.2,slot_width=2.45):
    c=copy.deepcopy(source);layout=c['layout'];bounds=copy.deepcopy(c['simulation']['bounds'])
    for bay in [*layout['bays'],*layout['reference_bays']]:
        bay.update(parking_style='rviz_rear',region_id='rviz',episode_bounds=bounds)
    layout['provenance_note']='Original RViz geometry plus separate synthetic parallel regions; not a measured unified MORAI map'
    layout['world_frame']='training_composite_m';layout['morai_connectable']=False
    layout['geometry_source']='MIXED_RVIZ_AND_SYNTHETIC_PARALLEL'
    layout['occupancy_source']='RVIZ_UNKNOWN_PLUS_SYNTHETIC_PARKED_CARS'
    layout['synthetic_regions']=[]
    for identifier,origin,yaw,side in [('parallel_right_01',[0.,60.],0.,1.),
                                      ('parallel_rotated_02',[-70.,-20.],math.pi/2,1.),
                                      ('parallel_left_03',[70.,40.],math.pi,-1.)]:
        region=parallel_region(identifier,origin,yaw,side,depth=slot_depth,width=slot_width)
        layout['bays'].append(region['bay']);layout['reference_bays'].extend([region['bay'],*region['neighbors']])
        layout['aisle_polygons'].append(region['road'])
        layout['aisle_exclusions'].extend([b['polygon'] for b in [region['bay'],*region['neighbors']]])
        layout['obstacles'].extend(region['obstacles']);layout['paint_lines'].extend(region['paint'])
        layout['synthetic_regions'].append(dict(id=identifier,source=region['bay']['source'],slot_depth_m=slot_depth,
                                               slot_width_m=slot_width,road_width_m=6.,origin=origin,yaw=yaw))
    old_ids=source['simulation']['aisle_start']['target_ids'];parallel_ids=[r['id'] for r in layout['synthetic_regions']]
    ids=old_ids+parallel_ids;weights={x:1. for x in old_ids}|{x:2. for x in parallel_ids}
    c['simulation']['aisle_start'].update(target_ids=ids,target_weights=weights)
    c['auto_training'].update(validation_seed_base=18000000,profiles=[dict(name='mixed_parallel_and_rviz',
        aisle_start=copy.deepcopy(c['simulation']['aisle_start']),simulation=dict(start_mode='aisle',aisle_probability=1.),
        validation='rear_parking/configs/validation_mixed_parallel.json')],
        retention_manifests=['rear_parking/configs/validation_longer_distance_95.json',
                             'rear_parking/configs/validation_far_near_retention.json'])
    c['auto_training']['validation_repeats_by_style']={'rviz_rear':1,'parallel':2}
    c['training']['freeze_obs_normalization']=True
    c['bootstrap'].update(train_episodes=180,dev_episodes=45,train_seed=20000000,dev_seed=20100000,
                          recalibrate_observations=True)
    return c


def resize_config(source,slot_depth,slot_width):
    """Rebuild every dependent synthetic shape; discard old curriculum snapshots.

    Training settings and original RViz geometry remain identical. Callers must
    validate/rebuild starts and use new evaluation manifests before training.
    """
    c=copy.deepcopy(source);layout=c['layout']
    margin=c['simulation']['containment_margin']+.045
    if slot_depth<=c['vehicle']['front']+c['vehicle']['rear']+2*margin or slot_width<=c['vehicle']['width']+2*margin:
        raise ValueError('Slot cannot contain the configured vehicle and required paint clearance')
    def equal_points(a,b):
        a=np.asarray(a,float);b=np.asarray(b,float)
        return a.shape==b.shape and np.allclose(a,b,rtol=0.,atol=1e-10)
    for region in layout['synthetic_regions']:
        identifier=region['id'];old_bay=next(b for b in layout['bays'] if b['id']==identifier)
        side=old_bay['road_side']
        old=parallel_region(identifier,region['origin'],region['yaw'],side,region['slot_depth_m'],region['slot_width_m'])
        new=parallel_region(identifier,region['origin'],region['yaw'],side,slot_depth,slot_width)
        for key,old_shapes,new_shapes in [
            ('aisle_polygons',[old['road']],[new['road']]),
            ('aisle_exclusions',[b['polygon'] for b in [old['bay'],*old['neighbors']]],
                                [b['polygon'] for b in [new['bay'],*new['neighbors']]])]:
            kept=[p for p in layout[key] if not any(equal_points(p,q) for q in old_shapes)]
            if len(layout[key])-len(kept)!=len(old_shapes):raise ValueError('Unrecognized source geometry; refusing partial resize')
            layout[key]=kept+new_shapes
        kept=[p for p in layout['paint_lines'] if not any(equal_points(p['points'],q['points']) for q in old['paint'])]
        if len(layout['paint_lines'])-len(kept)!=len(old['paint']):raise ValueError('Unrecognized source paint')
        layout['paint_lines']=kept+new['paint']
        layout['obstacles']=[o for o in layout['obstacles'] if o.get('region_id')!=identifier]+new['obstacles']
        layout['bays']=[new['bay'] if b['id']==identifier else b for b in layout['bays']]
        replaced={b['id'] for b in [old['bay'],*old['neighbors']]}
        layout['reference_bays']=[b for b in layout['reference_bays'] if b['id'] not in replaced]+[new['bay'],*new['neighbors']]
        region.update(slot_depth_m=slot_depth,slot_width_m=slot_width)
    layout['resize_note']='Synthetic slot, road edge, paint, parked cars and curb rebuilt together; old starts require revalidation'
    return c


class ParallelReference:
    def __init__(self,vehicle,radius=3.7,speed=.3,reverse_offset=.9,exit_heading=.10):
        if radius<=0 or math.atan(vehicle['wheelbase']/radius)>vehicle['max_steer']:
            raise ValueError('Reference radius exceeds configured front-wheel steering limit')
        if not all(math.isfinite(x) and x>0 for x in (speed,reverse_offset,exit_heading)):
            raise ValueError('Invalid parallel reference parameters')
        self.c=vehicle;self.radius=radius;self.speed=speed;self.phase='approach'
        self.reverse_offset=reverse_offset;self.exit_heading=exit_heading
        self.side=None;self.arc_x=None;self.alpha=None

    def predict(self,obs,deterministic=True):
        relative=np.asarray(obs[:2])*12.;difference=math.atan2(float(obs[2]),float(obs[3]))
        x,y=-relative@rotation(difference);heading=-difference
        v=float(obs[6])*self.c['max_speed'];steer=float(obs[7])*self.c['max_steer'];gear=1 if obs[8]>0 else -1
        if self.side is None:
            self.side=1. if y>=0 else -1.;theta=self.side*heading
            def arc_x(y_start):
                a=math.acos(np.clip((1+math.cos(theta)-y_start/self.radius)/2,-1,1))
                return 2*self.radius*math.sin(a)-self.radius*math.sin(theta),a
            guess=x
            for _ in range(30):
                y_start=self.side*y-(x-guess)*math.tan(theta);guess,self.alpha=arc_x(y_start)
            self.arc_x=guess-self.reverse_offset  # Enter rearward, then pull forward while countersteering.
            if math.hypot(x,y)<.6 and abs(heading)<.1:self.phase='center'
        theta=self.side*heading;delta=math.atan(self.c['wheelbase']/self.radius)
        target_steer=0.;target_speed=0.;stop=abs(v)<.008
        if self.phase=='approach':
            if x>self.arc_x+abs(v)/self.c['speed_gain']+.025:
                target_speed=-min(.4,max(.08,.5*(x-self.arc_x)))
            elif stop:self.phase='steer_in'
        if self.phase=='steer_in':
            target_steer=-self.side*delta
            if stop and abs(steer-target_steer)<.07 and gear==-1:self.phase='arc_in'
            elif gear==1:target_speed=-.15
        if self.phase=='arc_in':
            target_steer=-self.side*delta
            distance=(self.alpha-theta)*self.radius
            if distance>abs(v)/self.c['speed_gain']+.02:target_speed=-min(self.speed,max(.08,.5*distance))
            elif stop:self.phase='steer_out'
        if self.phase=='steer_out':
            target_steer=self.side*delta
            if stop and abs(steer-target_steer)<.07:self.phase='arc_out'
        if self.phase=='arc_out':
            target_steer=self.side*delta
            distance=(theta-self.exit_heading)*self.radius
            if distance>abs(v)/self.c['speed_gain']+.02:target_speed=-min(self.speed,max(.08,.5*distance))
            elif stop:self.phase='steer_forward'
        if self.phase=='steer_forward':
            target_steer=-self.side*delta
            if stop and abs(steer-target_steer)<.07:self.phase='forward_arc'
        if self.phase=='forward_arc':
            target_steer=-self.side*delta;distance=theta*self.radius
            if distance>abs(v)/self.c['speed_gain']+.02:target_speed=min(.16,max(.07,.5*distance))
            elif stop:self.phase='center'
        if self.phase=='center':
            target_steer=0.
            if abs(steer)>.07:target_speed=0.
            elif x<-abs(v)/self.c['speed_gain']-.025:target_speed=min(.2,max(.08,-.5*x))
            elif stop:self.phase='select_reverse'
        if self.phase=='select_reverse':
            target_steer=0.;target_speed=-.15 if gear==1 else 0.
            if gear==-1 and stop:self.phase='finish'
        if self.phase=='finish':target_steer=0.
        return np.clip([target_steer/self.c['max_steer'],target_speed/self.c['max_speed']],-1,1).astype(np.float32),None


class DemonstrationRestart:
    """Training-only oracle restart from nearest compatible demonstrated state.

    No validation trajectories are read. The learned policy never calls this.
    Restarted commands must still succeed in the physical simulator to be kept.
    """
    def __init__(self,directory,vehicle):
        import json
        root=Path(directory);description=json.loads((root/'dataset.json').read_text())
        source_config=yaml.safe_load((root/'config.yaml').read_text()) if (root/'config.yaml').exists() else {'bootstrap':{}}
        bootstrap=source_config['bootstrap'];self.plan=None;self.follower=bootstrap.get('parallel_follower',{})
        self.reference_params=bootstrap.get('parallel_reference',{})
        if bootstrap.get('parallel_plan'):
            self.plan=json.loads(Path(bootstrap['parallel_plan']).read_text())
        with np.load(root/'train.npz') as data:
            observations=data['observations'].copy();episode_ids=data['episode_ids'].copy()
        self.features=[];self.references=[];self.sides=[];self.vehicle=vehicle
        for ordinal,episode in enumerate(description['splits']['train']['episodes']):
            if episode.get('parking_style')!='parallel':continue
            if self.plan is not None:
                from .parallel_planner import PlannedParallelReference
                bay=next(b for b in source_config['layout']['bays'] if b['id']==episode['target_id'])
                teacher=PlannedParallelReference(vehicle,self.plan,side=bay['road_side'],**self.follower)
            else:teacher=ParallelReference(vehicle,**bootstrap.get('parallel_reference',{}))
            for index in np.flatnonzero(episode_ids==ordinal):
                obs=observations[index]
                snapshot=teacher.snapshot() if self.plan is not None else None
                teacher.predict(obs)
                self.features.append(self.feature(obs));self.sides.append(teacher.side)
                if self.plan is not None:self.references.append((snapshot,teacher.side,int(index)))
                else:self.references.append((teacher.phase,teacher.alpha,teacher.arc_x,teacher.side,int(index)))
        self.features=np.asarray(self.features);self.sides=np.asarray(self.sides)

    @staticmethod
    def feature(obs):
        difference=math.atan2(float(obs[2]),float(obs[3]));xy=-(np.asarray(obs[:2])*12.)@rotation(difference)
        return np.r_[xy,-difference,float(obs[6]),float(obs[7]),float(obs[8])]

    def restart(self,obs,side):
        scale=np.array([.4,.3,.15,.15,.25,.5]);distance=np.sum(((self.features-self.feature(obs))/scale)**2,axis=1)
        distance=np.where(self.sides==side,distance,np.inf);index=int(np.argmin(distance))
        if self.plan is not None:
            from .parallel_planner import PlannedParallelReference
            snapshot,reference_side,sample=self.references[index]
            teacher=PlannedParallelReference(self.vehicle,self.plan,side=reference_side,**self.follower);teacher.restore(snapshot)
        else:
            phase,alpha,arc_x,reference_side,sample=self.references[index]
            teacher=ParallelReference(self.vehicle,**self.reference_params);teacher.phase=phase;teacher.alpha=alpha;teacher.arc_x=arc_x;teacher.side=reference_side
        return teacher,dict(source_training_sample=sample,phase=teacher.phase,normalized_distance=float(distance[index]))


def main():
    import argparse
    from .env import load_config
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--slot-depth',type=float,default=6.2);p.add_argument('--slot-width',type=float,default=2.45)
    p.add_argument('--resize-existing',action='store_true',help='Rebuild synthetic geometry, remove old curriculum banks; validate new starts before training')
    a=p.parse_args()
    out=Path(a.output)
    if out.exists():raise ValueError('Preserve existing config')
    builder=resize_config if a.resize_existing else build_config
    out.write_text(yaml.safe_dump(builder(load_config(a.source),a.slot_depth,a.slot_width),sort_keys=False))


if __name__=='__main__':main()
