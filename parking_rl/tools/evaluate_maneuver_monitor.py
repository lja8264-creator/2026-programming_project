"""Run the exact continuous-controller retention evaluation on a checkpoint."""
import argparse
from pathlib import Path
from parking_rl.env import load_config
from parking_rl.learning import fixed_cases,write_json
from parking_rl.fresh_multimap_training import assessment
from parking_rl.maneuver_monitor import metrics,decision


def main():
    p=argparse.ArgumentParser();p.add_argument('bundle');p.add_argument('config');p.add_argument('output')
    p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    c=load_config(a.config);rule=c['training']['maneuver_retention'];path=Path(a.output)
    # A dedicated progress file directory avoids overwriting the live
    # controller's own evaluation progress while it continues to train.
    work=path.parent/(path.stem+'_progress');work.mkdir(exist_ok=True)
    result=assessment(a.bundle,c,fixed_cases(rule['manifest']),work,workers=a.workers)
    observed=metrics(result['episodes']);verdict=decision(observed,rule['reference_metrics'],rule)
    write_json(path,dict(metrics=observed,decision=verdict,evaluation=result))
    print(observed,verdict,flush=True)


if __name__=='__main__':main()
