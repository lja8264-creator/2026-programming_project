"""One-process PPO preparation and live preflight; load the frozen actor once."""
import argparse
from pathlib import Path
import time
from .direct_live import prepare,DirectTrialController
from .learning import write_json
from .morai_live import run


def session(config,bundle,snapshot,target,output,active=False,seconds=200.):
    root=Path(output)
    if root.exists():raise ValueError('Use a new session directory')
    root.mkdir(parents=True);begin=time.monotonic();control=None;actor=None
    try:
        report,actor=prepare(config,bundle,snapshot,target,root/'prepared',online=True,keep_actor=True)
        control=DirectTrialController(root/'prepared/report.json',root/'prepared/trajectory.json',actor=actor)
        prepared=time.monotonic()
        result=run(root/'prepared/report.json',root/'prepared/trajectory.json',root/'live',active=active,seconds=seconds,control=control)
        result['preparation_seconds']=prepared-begin
        result['session_seconds_excluding_python_import']=time.monotonic()-begin
        result['actor_loads']=1
        write_json(root/'summary.json',result)
        return result
    finally:
        # run also closes on its normal/fault paths; close covers early failures.
        if control is not None:control.close()
        elif actor is not None:actor.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('config','bundle','snapshot','target','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--active',action='store_true');p.add_argument('--seconds',type=float,default=200.)
    a=p.parse_args()
    result=session(a.config,a.bundle,a.snapshot,a.target,a.output,a.active,a.seconds)
    if result['result']=='stopped_fault' or a.active and result['result'] not in ('success','already_parked'):raise SystemExit(2)

if __name__=='__main__':main()
