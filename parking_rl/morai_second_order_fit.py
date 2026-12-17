"""Train-only identification of bounded delayed second-order velocity response."""
import argparse
import copy
import json
from pathlib import Path
import math
import numpy as np
from scipy.optimize import least_squares
from .longitudinal import SecondOrderLongitudinal
from .morai_component_fit import segments,prediction as first_prediction
from .morai_probe_analysis import aligned_samples
from .env import load_config


def prediction(c,part):
    plant=SecondOrderLongitudinal(c);v=part[0]['speed'];values=[v]
    for a,b in zip(part,part[1:]):
        dt=b['time']-a['time']
        v=plant.update(v,a['command']['target_speed'],dt);values.append(v)
    return np.asarray(values)


def residual(c,parts):return np.concatenate([prediction(c,p)-[r['speed'] for r in p] for p in parts])


def fit(config,train,validation,first_candidate,output):
    root=Path(output)
    if root.exists():raise ValueError('Use a new output directory')
    root.mkdir(parents=True);parts=segments(train);valid=segments(validation)
    if not parts or not valid:raise ValueError('Need independent train and validation records')
    original=copy.deepcopy(config['vehicle']);first=json.loads(Path(first_candidate).read_text())['candidate_vehicle']
    candidates=[];best=None
    def vehicle(x,delay):
        c=copy.deepcopy(first);c.update(longitudinal_model='second_order_v1',acceleration=float(x[2]),deceleration=float(x[3]))
        c['longitudinal_response']=dict(schema='second_order_v1',natural_frequency=float(x[0]),damping=float(x[1]),delay_s=delay,stop_gain=float(x[4]));return c
    for delay in [0.,.1,.2,.3,.4,.5]:
        result=least_squares(lambda x:residual(vehicle(x,delay),parts),[12.,.3,3.,6.,20.],
            bounds=([2.,.05,.2,.3,2.],[40.,1.5,8.,8.,40.]),loss='soft_l1',f_scale=.1,max_nfev=60)
        c=vehicle(result.x,delay);cost=float(np.mean(residual(c,parts)**2))
        row=dict(delay=delay,train_rmse=math.sqrt(cost),parameters=result.x.tolist(),optimizer_success=bool(result.success))
        candidates.append(row);print(row,flush=True)
        if best is None or cost<best[0]:best=(cost,c,result.x)
    _,selected,x=best
    def rmse(c,p,second):
        error=residual(c,p) if second else np.concatenate([first_prediction(c,q)[:,0]-[r['speed'] for r in q] for q in p])
        return float(np.sqrt(np.mean(error**2)))
    # Preserve accumulated response state across every phase. No pose origin is needed.
    continuous_train=[aligned_samples(train)];continuous_validation=[aligned_samples(validation)]
    report=dict(schema='second_order_v1',selected_on='TRAIN record only; validation not used in optimization or delay selection',
        train_grid=candidates,candidate_vehicle=selected,adopted=False,geometry_fixed=True,
        phasewise_train_rmse_mps=dict(original=rmse(original,parts,False),first_candidate=rmse(first,parts,False),second_order=rmse(selected,parts,True)),
        phasewise_validation_rmse_mps=dict(original=rmse(original,valid,False),first_candidate=rmse(first,valid,False),second_order=rmse(selected,valid,True)),
        continuous_train_rmse_mps=dict(original=rmse(original,continuous_train,False),first_candidate=rmse(first,continuous_train,False),second_order=rmse(selected,continuous_train,True)),
        continuous_validation_rmse_mps=dict(original=rmse(original,continuous_validation,False),first_candidate=rmse(first,continuous_validation,False),second_order=rmse(selected,continuous_validation,True)),
        limits='Channel surrogate at measured low speeds; no position-reference or full parking validation. Gear shift acknowledgement remains separate.')
    lower=np.array([2.,.05,.2,.3,2.]);upper=np.array([40.,1.5,8.,8.,40.]);names=['natural_frequency','damping','acceleration','deceleration','stop_gain']
    report['parameters_at_bounds']=[key for i,key in enumerate(names) if min(x[i]-lower[i],upper[i]-x[i])<1e-4]
    import yaml
    c=copy.deepcopy(config);c['vehicle']=selected;c['calibration_candidate']=dict(adopted=False,source=str(root/'report.json'),pose_reference_confirmed=False)
    (root/'candidate_NOT_ADOPTED.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    (root/'report.json').write_text(json.dumps(report,indent=2));return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['config','train','validation','first-candidate','output']:p.add_argument('--'+name,required=True)
    a=p.parse_args();r=fit(load_config(a.config),a.train,a.validation,a.first_candidate,a.output)
    print(json.dumps({k:v for k,v in r.items() if k!='train_grid' and k!='candidate_vehicle'},indent=2))


if __name__=='__main__':main()
