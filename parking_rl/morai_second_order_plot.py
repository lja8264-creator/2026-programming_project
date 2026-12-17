"""Plot continuous channel replay and measured MORAI data without phase resets."""
import argparse
import json
from pathlib import Path
import numpy as np
from .env import load_config
from .morai_probe_analysis import aligned_samples
from .morai_component_fit import prediction as first_prediction
from .morai_second_order_fit import prediction


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['config','record','first-candidate','second-candidate','output']:p.add_argument('--'+name,required=True)
    a=p.parse_args();part=aligned_samples(a.record);c=load_config(a.config)['vehicle']
    first=json.loads(Path(a.first_candidate).read_text())['candidate_vehicle'];second=json.loads(Path(a.second_candidate).read_text())['candidate_vehicle']
    t=np.array([r['time']-part[0]['time'] for r in part]);measured=np.array([r['speed'] for r in part]);target=np.array([r['command']['target_speed'] for r in part])
    baseline=first_prediction(c,part)[:,0];older=first_prediction(first,part)[:,0];new=prediction(second,part)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout='constrained')
    axes[0].plot(t,target,label='Actual target command',color='0.6',ls='--');axes[0].plot(t,measured,label='Measured MORAI',color='black',lw=1.4)
    axes[0].plot(t,baseline,label='Original 2D',alpha=.7);axes[0].plot(t,new,label='Second-order candidate',alpha=.8)
    axes[0].set_title('Independent validation: continuous speed replay, no phase resets');axes[0].set_ylabel('Speed (m/s)');axes[0].legend(ncol=2)
    axes[1].plot(t,baseline-measured,label='Original error');axes[1].plot(t,older-measured,label='First candidate error',alpha=.7);axes[1].plot(t,new-measured,label='Second-order error')
    axes[1].set_ylabel('Prediction minus measured (m/s)');axes[1].set_xlabel('Elapsed time (s)');axes[1].legend()
    for ax in axes:ax.grid(alpha=.25)
    fig.savefig(a.output,dpi=150);plt.close(fig)
    np.savez_compressed(str(Path(a.output).with_suffix('.npz')),time=t,measured=measured,target=target,original=baseline,first_candidate=older,second_order=new)


if __name__=='__main__':main()
