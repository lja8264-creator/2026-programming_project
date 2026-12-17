"""Use RViz's published metric paint, including stroke thickness, at unit scale."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from .geometry import rotation,wrap
from .layout_import import measure_bay
from .model import State,footprint


def marker_points(marker):
    if marker['frame']!='mgeo_local':raise ValueError('Need mgeo_local RViz markers')
    q=np.asarray(marker['quaternion'],float);norm=np.linalg.norm(q)
    if not .99<norm<1.01:raise ValueError('Invalid RViz marker orientation')
    x,y,z,w=q/norm
    r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    return np.asarray(marker['points'],float)@r.T+marker['position']


def read_paint(snapshot):
    lines=[]
    for m in snapshot['topics'].get('/parking/paint_map',[]):
        if m['action']!=0 or m['type']!=5:continue  # Marker.ADD, LINE_LIST
        if m['ns'] not in ('static_parking_layout_parking_paint','static_parking_layout_access_hatching'):continue
        points=marker_points(m)
        if len(points)%2 or not 0<float(m['scale'][0])<.5:raise ValueError('Invalid RViz paint')
        kind='parking_paint' if m['ns'].endswith('_parking_paint') else 'access_hatching'
        for segment in points[:,:2].reshape(-1,2,2):
            if np.linalg.norm(segment[1]-segment[0])<1e-6:continue
            lines.append(dict(points=segment.tolist(),width=float(m['scale'][0]),kind=kind))
    if not lines:raise ValueError('No RViz parking paint available')
    return lines


def point_segment_distances(points, segments):
    a=segments[:,0];d=segments[:,1]-a
    v=np.asarray(points)[:,None,:]-a
    t=np.clip(np.sum(v*d,axis=2)/np.sum(d*d,axis=1),0,1)
    return np.linalg.norm(v-t[:,:,None]*d,axis=2)


def snap_polygon(polygon, segments, tolerance=.15):
    """Intersect the four supported paint lines; never invent extra bay divisions."""
    p=np.asarray(polygon,float);selected=[]
    directions=segments[:,1]-segments[:,0];units=directions/np.linalg.norm(directions,axis=1)[:,None]
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        d=b-a;d/=np.linalg.norm(d)
        samples=np.linspace(a,b,17)
        distances=point_segment_distances(samples,segments)
        scores=distances.mean(0)
        scores[np.abs(units@d)<.995]=np.inf
        best=int(np.argmin(scores))
        if not np.isfinite(scores[best]) or distances[:,best].max()>tolerance:
            raise ValueError('Bay edge is not supported by RViz paint')
        selected.append(best)
    corners=[]
    for i in range(4):
        first=segments[selected[i-1]];second=segments[selected[i]]
        a=first[0];u=first[1]-a;b=second[0];v=second[1]-b
        system=np.column_stack((u,-v))
        if abs(np.linalg.det(system))<1e-8:raise ValueError('Parallel neighboring boundaries')
        t,_=np.linalg.solve(system,b-a);corners.append(a+t*u)
    corners=np.asarray(corners)
    if np.max(np.linalg.norm(corners-p,axis=1))>tolerance*2:raise ValueError('Excessive RViz corner correction')
    return corners,selected


def centered_clearance(bay,vehicle):
    boundary=np.asarray(bay['polygon'],float);edges=np.roll(boundary,-1,axis=0)-boundary
    area=np.sum(boundary[:,0]*np.roll(boundary[:,1],-1)-boundary[:,1]*np.roll(boundary[:,0],-1))
    normals=np.column_stack((-edges[:,1],edges[:,0]))*np.sign(area)
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    goal=np.array([bay['x'],bay['y']])-rotation(bay['yaw'])@np.array([(vehicle['front']-vehicle['rear'])/2,0.])
    car=footprint(State(x=goal[0],y=goal[1],yaw=bay['yaw']),vehicle)
    distances=np.sum((car[:,None,:]-boundary[None,:,:])*normals[None,:,:],axis=2).min(0)
    distances-=bay.get('boundary_line_width',0.)/2
    long=np.linalg.norm(edges,axis=1)>3.5
    return dict(minimum_side_clearance_m=float(distances[long].min()),
                minimum_end_clearance_m=float(distances[~long].min()),
                fully_inside_paint=bool(np.all(distances>=0)))


def attach_rviz(config, snapshot_path, trace_path):
    snapshot=json.loads(Path(snapshot_path).read_text());trace=json.loads(Path(trace_path).read_text())
    if trace.get('frame_id')!='mgeo_local' or trace.get('map_id')!=1:raise ValueError('Trace frame/map mismatch')
    lines=read_paint(snapshot);white=[line for line in lines if line['kind']=='parking_paint']
    segments=np.array([line['points'] for line in white])
    original=np.array([line['points'] for line in trace['lines'] if line.get('kind')=='parking_paint'])
    if original.shape!=segments.shape or not np.allclose(original,segments,atol=1e-6):
        raise ValueError('Live RViz geometry differs from trace: verify correspondence before import')
    result=copy.deepcopy(config);layout=result['layout']
    center=np.array(layout['world_origin']);r=rotation(layout['world_yaw']);catalog=[];corrections={}
    for row in trace['selectable_bays']:
        if row.get('kind')!='standard_angled':continue
        polygon,indices=snap_polygon(row['polygon'],segments)
        bay=measure_bay(polygon,row['id'],'LIVE_RVIZ_PAINT_BOUNDARIES',center,row['entrance_edge'])
        xy=(np.array([bay['x'],bay['y']])-center)@r
        bay.update(x=float(xy[0]),y=float(xy[1]),yaw=wrap(bay['yaw']-layout['world_yaw']),
                   polygon=((polygon-center)@r).tolist(),boundary_line_width=max(white[i]['width'] for i in indices),
                   entrance_edge=row['entrance_edge'])
        bay['centered_clearance']=centered_clearance(bay,result['vehicle'])
        catalog.append(bay)
        corrections[row['id']]=float(np.max(np.linalg.norm(polygon-np.array(row['polygon']),axis=1)))
    by_id={bay['id']:bay for bay in catalog}
    layout['bays']=[copy.deepcopy(by_id[b['id']]) for b in layout['bays']]
    layout['reference_bays']=catalog
    layout['paint_lines']=[dict(line,points=((np.array(line['points'])-center)@r).tolist()) for line in lines]
    layout['geometry_source']='LIVE_RVIZ_PAINT_BOUNDARIES'
    layout['render_near_half_extent']=[9.,7.]
    layout['rviz_topic']='/parking/paint_map'
    layout['live_geometry_alignment_verified']=False  # RViz match != simulator ground-truth validation
    audit=dict(topic='/parking/paint_map',paint_segments=len(lines),white_segments=len(white),
               source_line_endpoint_max_error_m=float(np.max(np.abs(original-segments))),
               corner_snap_displacements_m=corrections,bays=catalog,
               vehicle_dimensions=result['vehicle'],rviz_vehicle_markers=snapshot['topics'].get('/map_scene/vehicle'),
               physical_scale=1.0,simulator_ground_truth_geometry_verified=False,
               source_sha256={str(p):hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (snapshot_path,trace_path)})
    return result,audit


def main():
    import argparse
    from .env import load_config
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default='rear_parking/configs/default.yaml')
    p.add_argument('--snapshot',default='rear_parking/reports/rviz_parking_snapshot.json')
    p.add_argument('--trace',default='config/topdown_parking_lines.json')
    p.add_argument('--output',default='rear_parking/configs/default.yaml')
    p.add_argument('--report',default='rear_parking/reports/rviz_geometry_comparison.json');a=p.parse_args()
    config,audit=attach_rviz(load_config(a.config),a.snapshot,a.trace)
    Path(a.output).write_text('# RViz metric paint at unit scale; actual simulator geometry alignment remains unverified.\n'+yaml.safe_dump(config,sort_keys=False))
    Path(a.report).write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(dict(segments=audit['paint_segments'],maximum_line_error_m=audit['source_line_endpoint_max_error_m'],
                          target=config['layout']['bays'][0]),indent=2))


if __name__=='__main__':main()
