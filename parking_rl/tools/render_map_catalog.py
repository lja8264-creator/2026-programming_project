#!/usr/bin/env python3
"""Render mapped parking availability (not vacancy or policy success)."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from parking_rl.env import load_config
from parking_rl.geometry import rotation


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='rear_parking/configs/ppo_map_catalog_v4/config.yaml')
    p.add_argument('--output',default='rear_parking/reports/ppo_map_catalog_v4/catalog_overview.png')
    a=p.parse_args();c=load_config(a.config);layout=c['layout'];r=rotation(layout['world_yaw']);origin=np.array(layout['world_origin']);targets=set(c['direct_ppo']['target_ids'])
    fig,axes=plt.subplots(1,2,figsize=(14,8))
    for ax,limits,title in zip(axes,[(-15,50,1015,1075),(-10,42,1080,1135)],['Surveyed lot: 21 selectable targets','Other mapped bays: access/fit checks pending']):
        for points in layout['aisle_polygons']:ax.add_patch(Polygon(np.array(points)@r.T+origin,facecolor='#ebeff0',edgecolor='#cbd2d5',lw=.5))
        for row in layout['map_catalog']['raw_records']:
            if row['kind']=='area_group':ax.add_patch(Polygon(row['polygon'],fill=False,edgecolor='#9c9c9c',lw=.7,ls='--'))
        for bay in layout['bays']:
            points=np.array(bay['polygon'])@r.T+origin;center=np.array([bay['x'],bay['y']])@r.T+origin;reason=bay.get('catalog_reason','')
            color='#009daf' if bay['id'] in targets else '#a16cc3' if '특수' in reason else '#d94444' if '차체' in reason else '#e5a333'
            ax.add_patch(Polygon(points,facecolor=color+'30',edgecolor=color,lw=1.2))
            if limits[0]<center[0]<limits[1] and limits[2]<center[1]<limits[3]:
                ax.text(*center,bay.get('display_name',bay['id'].replace('angled_','')),fontsize=6,ha='center',va='center')
        ax.set(xlim=limits[:2],ylim=limits[2:],aspect='equal',title=title,xlabel='Map x (m)',ylabel='Map y (m)');ax.grid(alpha=.16)
    labels=[('#009daf','Selectable experimental PPO target'),('#e5a333','Aisle/access unverified'),('#d94444','Vehicle clearance insufficient'),('#a16cc3','Special designation excluded'),('#9c9c9c','Area group (not an individual bay)')]
    fig.legend(handles=[Line2D([0],[0],color=color,lw=3,label=label) for color,label in labels],loc='lower center',bbox_to_anchor=(.5,.005),ncol=3,fontsize=8)
    fig.suptitle('Mapped parking catalog: original 11 + 10 newly connected targets',fontsize=15)
    fig.text(.5,.095,'Geometry/access checks only. Occupancy UNKNOWN. PPO parking success is evaluated separately.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.15,1,.96]);out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);fig.savefig(out,dpi=130);plt.close(fig)

if __name__=='__main__':main()
