"""Training-only cost for repeated stationary commands; never changes actions."""
import math


def validate_idle(config):
    rate=config['reward'].get('idle',0.)
    grace=config['simulation'].get('idle_grace_s',3.)
    if not math.isfinite(rate) or rate>0 or not math.isfinite(grace) or grace<0:
        raise ValueError('Invalid idle reward configuration')


def idle_cost(previous,elapsed,*,stopped,zero_command,eligible,rate,grace):
    if not eligible or not stopped or not zero_command:return 0.,0.
    current=previous+elapsed
    charged=max(0.,current-grace)-max(0.,previous-grace)
    return current,rate*charged
