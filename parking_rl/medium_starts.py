"""Editable starts, with a separate map/bay store for each configured tier."""
import fcntl
import json
from pathlib import Path

EDITABLE_TIERS = {'medium': '중급', 'upper_middle': '중상급', 'hard': '고급'}

def saved_starts(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def update_starts(path, edits):
    path = Path(path)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        starts = saved_starts(path)
        for (map_key, bay_id), pose in edits.items():
            bays = starts.setdefault(map_key, {})
            if pose is None:
                bays.pop(bay_id, None)
            else:
                bays[bay_id] = pose
            if not bays:
                del starts[map_key]
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(starts, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)


def medium_options(index, state, tier='medium'):
    if tier not in EDITABLE_TIERS:
        raise ValueError(f'Unsupported editable tier: {tier}')
    return dict(stage=3, bay_index=index, start_kind=f'entry_{tier}_manual',
                randomize_guard=True, state=dict(state))
