#!/usr/bin/env python3
"""Plot labelled mock geometry and a separately recorded real-MORAI speed trace."""
import importlib.util,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from morai_navigation.local_route_core import LocalRouteSelector
from morai_navigation.lattice_inspection import InspectionConfig,inspect_candidates
from morai_navigation.maneuver_connector import fit_maneuver,maneuver_prefix,ManeuverSettings

root=Path(__file__).resolve().parents[1]
class Road:
    def contains(self,p,y):return bool((abs(p[:,:,1])<8.).all())
ref=np.c_[np.arange(0.,200.25,.25),np.zeros(801)];cfg=InspectionConfig(transition=16.)
def make(cls=LocalRouteSelector,new=True):
    extra=dict(avoidance_distance_enabled=True,prioritize_global_return=True) if new else {}
    return cls(ref,Road(),cfg,prefix_braking=(.85,1.),fixed_cruise_speed=True,**extra)
def update(core,pose,obs,t,key):
    r=inspect_candidates(pose,obs,cfg,ref,reference_source='GLOBAL_PATH')
    return r,core.update(r,pose,obs,t,key)
oldfile=root/'verification/proximity_before_source_20261101/local_route_core.py'
spec=importlib.util.spec_from_file_location('morai_navigation._proximity_before_core',oldfile)
oldmodule=importlib.util.module_from_spec(spec);spec.loader.exec_module(oldmodule)
old=make(oldmodule.LocalRouteSelector,False);new=make();pose=np.array([0.,0.,0.,3.])
obs=[dict(id=1,center=np.array([32.,0.,1.]),size=np.array([4.,40.,1.5]),yaw=0.)]
_,before=update(old,pose,obs,0.,1);diagnostic,after=update(new,pose,obs,0.,1)
assert before['path'] is None and after['path'] is not None
assert new.validate(after['path'],pose,obs)[0]
joining=make();p=np.array([20.,3.9,0.,3.])
connector=fit_maneuver(ref,p,[],joining.road,cfg,20.,35.,70.,ManeuverSettings(max_solve_s=.3),validate=joining.validate)
assert connector is not None
joining.active=maneuver_prefix(connector,ref,joining.arc,p,20.,35.,cfg);joining.pass_station=30.;joining.mode='FOLLOW_LOCAL'
i=np.argmin(abs(connector['xy'][:,0]-40.));p=np.r_[connector['xy'][i],connector['yaw'][i],3.]
for now,key in ((0.,1),(.2,2),(.4,3)):_,joined=update(joining,p,[],now,key)
assert joined['state']=='RETURN_GLOBAL' and joining.validate(joined['path'],p,[])[0]
rows=[json.loads(l)for l in (root/'verification/proximity_policy_morai_20261101.jsonl').open()]
fig,axes=plt.subplots(1,3,figsize=(18,5.5))
a=axes[0];a.axhspan(-8,8,color='#eee');a.add_patch(Rectangle((30,-8),4,16,color='#d65c5c',alpha=.7,label='Object spans all lanes'))
a.axhline(0,color='gray',ls='--',label='Global reference');xy=after['path']['xy'];a.plot(xy[:,0],xy[:,1],color='green',lw=4,label='New: checked stopping prefix')
a.scatter([0],[0],color='red',marker='x',s=130,label='Before: immediate STOP')
a.text(1,5.8,f"New target cap: {after['speed_mps']*3.6:.1f} km/h\nInteraction range: {new.avoidance_trigger_distance(3.):.1f} m\nReplan before reaching this finite endpoint",fontsize=9)
a.set(xlim=(-2,36),ylim=(-8,8),xlabel='Map x (m)',ylabel='Map y (m)',title='MOCK INPUT: far blockage, no immediate stop');a.legend(loc='lower left',fontsize=8)
a=axes[1];a.axhline(0,color='gray',ls='--',label='Global reference')
mask=connector['xy'][:,0]>=p[0];a.plot(connector['xy'][mask,0],connector['xy'][mask,1],color='#dd8a20',lw=2,label='Before: saved late return')
xy=joined['path']['xy'];a.plot(xy[:,0],xy[:,1],color='#1673bd',lw=3,label='New: safe priority return')
a.scatter([p[0]],[p[1]],color='black',s=35,label='Current ego (blocker passed)')
a.axvline(30,color='gray',ls=':',label='Remembered pass station')
a.set(xlim=(25,90),ylim=(-1,5),xlabel='Map x (m)',ylabel='Map y (m)',title='MOCK INPUT: safe global join has priority');a.legend(loc='lower right',fontsize=8)
a=axes[2];t=np.array([x['elapsed_s']for x in rows]);v=np.array([x['pose'][3]*3.6 for x in rows]);target=[(x.get('control')or{}).get('target_speed_mps',0)*3.6 for x in rows]
a.plot(t,v,label='Actual measured speed',color='#1673bd');a.plot(t,target,label='Requested speed',color='#dd8a20',alpha=.7)
ramps=[i for i,x in enumerate(rows)if(x['controller'].get('corner_hold_context')or{}).get('finite_clearance_recovery')and(x['controller'].get('corner_speed_hold')or{}).get('state')=='TURN_RAMP']
if ramps:a.scatter(t[ramps],v[ramps],color='green',s=18,label='Finite-clearance bounded recovery')
a.set(xlabel='Elapsed time (s)',ylabel='Speed (km/h)',ylim=(-.5,32),title='REAL MORAI: user destination completed');a.grid(alpha=.3);a.legend(fontsize=8)
fig.suptitle('Mock collision/return geometry and real driving evidence are separate tests')
fig.tight_layout();fig.savefig(root/'verification/proximity_policy_evidence_20261101.png',dpi=140);plt.close(fig)
report=dict(mock_only=dict(before_state=before['state'],after_state=after['state'],prefix_checked=True,target_cap_mps=after['speed_mps'],trigger_distance_m=new.avoidance_trigger_distance(3.),return_state=joined['state'],old_return_start_station=connector['return_start_station'],new_return_ego_station=float(p[0]),pass_memory_preserved=joining.pass_station==30.),real_morai=dict(finite_ramp_samples=len(ramps),note='Real run follows the current user global route; no NPC was inserted and avoidance/return was validated by mock inputs separately.'))
(root/'verification/proximity_policy_evidence_20261101.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
