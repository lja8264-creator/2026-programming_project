#!/usr/bin/env python3
"""Plot the isolated DDS replay; never connects to ROS or MORAI."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(source,destination):
    data=json.loads(source.read_text())
    fig,(speed,state)=plt.subplots(2,1,figsize=(10,6.5),sharex=True,layout='constrained')
    for key,label,color in [('disabled_default_policy','Manual reset policy','#999999'),
                            ('fresh_low_speed','Conditional recovery enabled','#176bd6')]:
        case=data['cases'][key]
        rows=[row for row in case['commands'] if row['phase']!='boot']
        start=rows[0]['t'];times=[row['t']-start for row in rows]
        targets=[3.6*row['target_mps'] if row['active'] and not row['stop'] else 0. for row in rows]
        speed.step(times,targets,where='post',label=label,color=color,lw=2)
        if key=='fresh_low_speed':
            approved=case['last_recovery']['target_speed_mps']*3.6
            speed.axhline(approved,ls='--',lw=1,color='#186d41',label=f'Approved restart ceiling: {approved:.1f} km/h')
            safety=[row for row in case['safety'] if row['phase']!='boot']
            state.step([row['t']-start for row in safety],[int(row['latched']) for row in safety],where='post',label='Emergency latch',color='#b72e35')
            state.step(times,[int(row['active']) for row in rows],where='post',label='Tracker active',color=color)
    speed.set_ylabel('Issued active speed target (km/h)');speed.set_ylim(-.15,4.1)
    speed.grid(alpha=.25);speed.legend(loc='upper left')
    state.set_yticks([0,1],['False','True']);state.set_ylim(-.15,1.35)
    state.set_xlabel('Time since seeded emergency stop (s)');state.grid(alpha=.25);state.legend(loc='upper left',ncol=2)
    fig.suptitle('Isolated ROS / DDS recovery replay\nCommand targets only — no MORAI driving or vehicle dynamics verification',fontsize=12)
    fig.savefig(destination,dpi=160)
    plt.close(fig)


def main():
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,default=root/'verification/conditional_recovery_ros_integration_20261101.json')
    parser.add_argument('--output',type=Path,default=root/'verification/conditional_recovery_comparison_20261101.png')
    args=parser.parse_args();plot(args.source,args.output);print(args.output)


if __name__=='__main__':main()
