#!/usr/bin/env python3
"""Plot recorded real MORAI pose/speed/state; no replay or vehicle control."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap=argparse.ArgumentParser();ap.add_argument('result',type=Path);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    data=json.loads(args.result.read_text());positions=np.asarray(data['positions']);route=data['last_messages']['route']['poses']
    xy=np.array([[p['pose']['position']['x'],p['pose']['position']['y']] for p in route])
    fig,(map_ax,speed_ax)=plt.subplots(1,2,figsize=(13,7),layout='constrained')
    map_ax.plot(*xy.T,':',color='#18864a',lw=2,label='Planned global path')
    map_ax.plot(positions[:,1],positions[:,2],color='#1976e8',lw=1.6,label='Recorded MORAI trajectory')
    map_ax.scatter(*positions[0,1:3],color='black',marker='o',label='Start');map_ax.scatter(*xy[-1],color='green',marker='*',s=120,label='Route destination')
    map_ax.scatter(*positions[-1,1:3],color='#d86b11',marker='x',s=70,label='Final recorded pose')
    map_ax.set_aspect('equal');map_ax.set_xlabel('mgeo_local X (m)');map_ax.set_ylabel('mgeo_local Y (m)');map_ax.grid(alpha=.25)
    map_ax.legend(loc='center left',bbox_to_anchor=(1.08,.5),fontsize=8)
    speed_ax.plot(positions[:,0],positions[:,4]*3.6,color='#1976e8',lw=1.2)
    post=data.get('post_stop_verification')
    if post:
        map_ax.scatter(*post['xy'],color='#b34300',marker='+',s=90,label='Verified stopped pose')
        speed_ax.scatter(post['elapsed_s'],post['speed_mps']*3.6,color='#b34300',marker='x',s=40,label='Separate post-stop observation')
        map_ax.legend(loc='center left',bbox_to_anchor=(1.08,.5),fontsize=8)
    speed_ax.axhline(30.,color='gray',ls=':',lw=.8,label='Configured 30 km/h maximum')
    speed_ax.set_xlabel('Recorded time (s)');speed_ax.set_ylabel('Actual speed (km/h)');speed_ax.grid(alpha=.25);speed_ax.legend(fontsize=8)
    goal_error=float(np.linalg.norm(positions[-1,1:3]-xy[-1]));distance=float(np.linalg.norm(np.diff(positions[:,1:3],axis=0),axis=1).sum())
    if post:goal_error=post['route_end_distance_m']
    fig.suptitle(f"Real MORAI recording: {data['reason']} / finished={data['finished']}\nActual distance {distance:.1f}m; final route-point error {goal_error:.3f}m; peak {data['peak_speed_kmh']:.1f}km/h",fontsize=12)
    fig.savefig(args.output,dpi=150);plt.close(fig)
    print(json.dumps(dict(output=str(args.output),actual_distance_m=distance,final_route_error_m=goal_error)))


if __name__=='__main__':main()
