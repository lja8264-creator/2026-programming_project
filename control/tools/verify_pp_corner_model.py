"""Offline bicycle comparison only; no ROS, sockets or real vehicle commands."""
import numpy as np,math,json
from morai_navigation.pursuit_geometry import PurePursuitSettings,pursuit_geometry

def run(radius,settings,lane=False):
    if lane:
        x=np.arange(0,140,.1);u=np.clip((x-30)/35,0,1);xy=np.c_[x,3.5*(10*u**3-15*u**4+6*u**5)];v=50/3.6
    else:
        x=np.arange(0,30,.1);a=np.arange(0,math.pi/2,.1/radius)
        xy=np.vstack([np.c_[x,np.zeros(len(x))],np.c_[30+radius*np.sin(a),radius*(1-np.cos(a))],np.c_[np.full(400,30+radius),radius+np.arange(400)*.1]]);v=20/3.6
    arc=np.r_[0,np.linalg.norm(np.diff(xy,axis=0),axis=1).cumsum()];yaw=np.unwrap(np.arctan2(*np.gradient(xy,axis=0)[:,::-1].T));k=np.abs(np.gradient(yaw,arc))
    pose=np.array([0.,0.,0.,v]);steer=0.;err=[];cmd=[];progress=0.
    for t in np.arange(0,arc[-1]/v-.8,.02):
        i=np.argmin(np.linalg.norm(xy-pose[:2],axis=1));progress=max(progress,arc[i]);g=pursuit_geometry(xy,arc,k,progress,pose,settings)
        steer+=np.clip(g.desired_steer-steer,-settings.steering_rate_per_second*.02,settings.steering_rate_per_second*.02)
        pose[:2]+=.02*v*np.array([math.cos(pose[2]),math.sin(pose[2])]);pose[2]+=.02*v*math.tan(steer*settings.max_steer_rad)/2.7
        err.append(float(np.linalg.norm(xy-pose[:2],axis=1).min()));cmd.append(steer)
    return dict(max_error_m=max(err),rms_error_m=float(np.sqrt(np.mean(np.array(err)**2))),max_steer=max(abs(np.array(cmd))))
if __name__=='__main__':
    out={}
    for name,base,time,angle,minimum in [('before',2,.8,.5,1.2),('candidate',3,.55,.4,2),('short',2,.55,.35,1.5)]:
        s=PurePursuitSettings(curvature_lookahead=True,turn_preview_angle=angle,minimum_lookahead=minimum,steering_rate_per_second=2,lookahead_base_m=base,lookahead_time_s=time,maximum_lookahead_m=12)
        out[name]={str(r):run(r,s) for r in [10,15,25]};out[name]['lane']=run(0,s,True)
    print(json.dumps(out,indent=2))
