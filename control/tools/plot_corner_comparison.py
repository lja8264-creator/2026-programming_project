#!/usr/bin/env python3
"""Plot recorded real-MORAI telemetry; no ROS initialization or actuation."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before',type=Path);parser.add_argument('after',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--post-stop',type=Path,help='Separate fresh physical-stop verification for the after run')
    args=parser.parse_args()
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    summaries=[];traces=[]
    for col,(file,label) in enumerate(((args.before,'Before: velocity mode'),(args.after,'After: acceleration mode'))):
        rows=[json.loads(line) for line in file.open()]
        poses=np.array([r['pose'] for r in rows],float)
        traces.append(poses[:,:2])
        station=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1))]
        target=np.array([(r.get('control') or {}).get('target_speed_mps',0.) for r in rows])*3.6
        active=np.array([(r.get('controller') or {}).get('active',False) for r in rows])
        latch=np.array([(r.get('safety') or {}).get('emergency_latched',False) for r in rows])
        moving=np.flatnonzero(poses[:,3]>.5);first=moving[0] if len(moving) else len(rows)
        interruptions=(np.arange(len(rows))>=first)&(~active)&(station<station[-1]-3.)
        ax=axes[0,col];ax.plot(poses[:,0],poses[:,1],color='#1976d2',label='Actual vehicle')
        if np.any(interruptions):ax.scatter(poses[interruptions,0],poses[interruptions,1],color='red',s=24,label='Inactive before goal')
        if np.any(latch):ax.scatter(poses[latch,0],poses[latch,1],marker='x',color='black',s=70,label='Emergency latch')
        ax.set_aspect('equal',adjustable='datalim');ax.set_title(label);ax.set_xlabel('Map x (m)');ax.set_ylabel('Map y (m)');ax.legend()
        ax=axes[1,col];ax.plot(station,poses[:,3]*3.6,label='Actual speed',color='#1976d2');ax.plot(station,target,label='Requested speed',color='#ef8c00',alpha=.8)
        if np.any(interruptions):ax.scatter(station[interruptions],poses[interruptions,3]*3.6,color='red',s=10)
        ax.set_ylim(-.5,33);ax.set_xlabel('Recorded distance travelled (m)');ax.set_ylabel('Speed (km/h)');ax.legend();ax.grid(alpha=.3)
        summaries.append(dict(file=str(file),distance_m=float(station[-1]),peak_kmh=float(max(poses[:,3])*3.6),
            inactive_samples_before_last_3m=int(sum(interruptions)),emergency_samples=int(sum(latch))))
    if args.post_stop:
        stop=json.loads(args.post_stop.read_text());p=stop['ros_state']['pose']['position']
        station=summaries[1]['distance_m']+float(np.linalg.norm(np.array([p['x'],p['y']])-traces[1][-1]))
        axes[0,1].scatter([p['x']],[p['y']],color='green',marker='D',s=35,label='Separate post-run stop check')
        axes[1,1].scatter([station],[stop['actual_speed_mps']*3.6],color='green',marker='D',s=35,label='Separate post-run stop check')
        axes[0,1].legend(fontsize=8);axes[1,1].legend(fontsize=9)
    xy=np.concatenate(traces);lo=xy.min(axis=0)-5.;hi=xy.max(axis=0)+5.
    for ax in axes[0]:
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal',adjustable='box')
    for ax in axes[1]:ax.set_xlim(0.,max(v['distance_m'] for v in summaries)+2.)
    fig.suptitle('Same start and destination; recorded MORAI dynamics, not a synthetic replay')
    fig.tight_layout();fig.savefig(args.output,dpi=150);plt.close(fig)
    args.output.with_suffix('.json').write_text(json.dumps(summaries,indent=2)+'\n')


if __name__=='__main__':main()
