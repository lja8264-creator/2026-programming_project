"""Plot actual MORAI probe recordings and independently evaluated channel fits."""
import argparse
import json
from pathlib import Path
import numpy as np
from .morai_probe_analysis import aligned_samples


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--record',required=True);p.add_argument('--fit',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=aligned_samples(a.record);t=np.array([x['time']-s[0]['time'] for x in s])
    fig,ax=plt.subplots(3,1,figsize=(11,9),layout='constrained')
    ax[0].plot(t,[x['command']['target_speed'] for x in s],label='Target speed')
    ax[0].plot(t,[x['speed'] for x in s],label='Measured MORAI speed',lw=1.2);ax[0].set_ylabel('Speed (m/s)');ax[0].legend();ax[0].set_title('Independent MORAI low-speed validation: actual recorded data')
    ax[1].plot(t,np.degrees([x['command']['target_steer'] for x in s]),label='Command angle')
    ax[1].plot(t,np.degrees([x['raw_steer'] for x in s]),label='Measured front-wheel angle',lw=1);ax[1].set_ylabel('Steering (degrees)');ax[1].set_xlabel('Elapsed time (s)');ax[1].legend()
    d=json.loads(Path(a.fit).read_text());old=np.array(d['validation_original_rmse']);new=np.array(d['validation_candidate_rmse']);ratio=100*new/old;x=np.arange(2)
    ax[2].bar(x-.18,[100,100],.36,label='Original 2D');bars=ax[2].bar(x+.18,ratio,.36,label='Fitted candidate (NOT adopted)')
    for bar,value in zip(bars,ratio):ax[2].text(bar.get_x()+bar.get_width()/2,value+2,f'{value:.1f}%',ha='center')
    ax[2].set_xticks(x,[f'Speed: {old[0]:.3f} -> {new[0]:.3f} m/s',f'Steering: {np.degrees(old[1]):.2f} -> {np.degrees(new[1]):.2f} degrees'])
    ax[2].set_ylabel('RMSE (% of original 2D)');ax[2].set_ylim(0,125);ax[2].legend();ax[2].set_title('Phase-initialized channels; not full-trajectory validation')
    for axis in ax:axis.grid(alpha=.2)
    fig.savefig(a.output,dpi=150);plt.close(fig)


if __name__=='__main__':main()
