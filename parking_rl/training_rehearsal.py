"""Keep ordinary parking in every focused parallel-curriculum rollout."""
import copy
import json
from pathlib import Path


def attach_rehearsal(config,primary,focus_targets):
    settings=config.get('training_rehearsal')
    if not settings:return primary,list(focus_targets),None
    replay=json.loads(Path(settings['start_bank']).read_text())['starts']
    replay_ids=list(settings['target_ids']);known={b['id']for b in config['layout']['bays']}
    if not replay or not replay_ids or len(set(replay_ids))!=len(replay_ids)or not set(replay_ids)<=known:
        raise ValueError('Invalid rehearsal parking targets/bank')
    def target(row):return config['layout']['bays'][row['bay_index']]['id']
    if {target(row)for row in replay}!=set(replay_ids):raise ValueError('Rehearsal bank does not match its targets')
    focus=[key for key in focus_targets if key not in replay_ids]
    selected=[copy.deepcopy(row)for row in primary if target(row)in focus]
    if not focus or {target(row)for row in selected}!=set(focus):
        raise ValueError('Rehearsal requires nonempty separate focus scenarios')
    pools=[dict(name='parallel_focus',target_ids=focus),dict(name='ordinary_parking',target_ids=replay_ids)]
    return selected+copy.deepcopy(replay),focus+replay_ids,pools
