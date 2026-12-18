"""Compare paired checkpoint trials on the exact same validation cases."""
import argparse
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from parking_rl.learning import write_json


def compare(root):
    def read(path):
        return json.loads(path.read_text())

    arms = ('control', 'candidate')
    source = read(root/'source/metadata.json')['timesteps']
    with ZipFile(root/'source/model.zip') as checkpoint:
        initial_params = checkpoint.read('policy.pth')
        initial_optimizer = checkpoint.read('policy.optimizer.pth')
    for arm in arms:
        with ZipFile(root/arm/'initial/model.zip') as checkpoint:
            if initial_params != checkpoint.read('policy.pth') or initial_optimizer != checkpoint.read('policy.optimizer.pth'):
                raise ValueError(f'Starting policy or optimizer does not match archived source: {arm}')
        b = read(root/arm/'benchmark.json')
        if b['initial_timesteps'] != source or b['final_timesteps'] != source+4096 or b['stop_reason']:
            raise ValueError(f'Incomplete or unmatched PPO run: {arm}')
    metrics = {arm:{} for arm in arms}
    changes = {}
    for label,stage,group,size in [('entry',2,None,90),('parallel',2,'parallel',24),
                                  ('correction',1,None,36),('finish',0,None,36)]:
        flags = {}
        for arm in arms:
            rows = read(root/arm/f'eval_{stage}.json')['episodes']
            if group:
                rows = [r for r in rows if r['task_group'] == group]
            flags[arm] = {(r['case'],r['seed']):r['reason'] == 'success' and r['line_crossings'] == 0 for r in rows}
            if len(flags[arm]) != size:
                raise ValueError(f'Incomplete validation group: {label}')
            metrics[arm][label] = dict(clean_success=sum(flags[arm].values()),cases=size,
                                       reasons=dict(Counter(r['reason'] for r in rows)))
        a,b = flags.values()
        if a.keys() != b.keys():
            raise ValueError('Validation cases differ')
        changes[label] = dict(gained=[k[0] for k in a if b[k] and not a[k]],
                              lost=[k[0] for k in a if a[k] and not b[k]])
    old,new = metrics.values()
    passed = (new['parallel']['clean_success'] > old['parallel']['clean_success']
              and new['entry']['clean_success'] >= old['entry']['clean_success']
              and new['finish']['clean_success'] >= max(35,old['finish']['clean_success'])
              and new['correction']['clean_success'] >= max(31,old['correction']['clean_success']))
    result = dict(source_steps=source, steps_per_arm=4096, metrics=metrics, paired_changes=changes,
                  selection='candidate' if passed else 'keep_running_original')
    write_json(root/'comparison.json',result)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    compare(parser.parse_args().root.resolve())
