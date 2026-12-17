"""Concatenate independent real episodes; preserve source rewards and full prefixes."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import yaml
from .env import load_config
from .learning import fingerprint,write_json
from .bootstrap import profile_config


def merge(config,sources,output):
    root=Path(output)
    if root.exists():raise ValueError('Merged dataset output must be new')
    root.mkdir(parents=True);c=profile_config(config);c['bootstrap']['balanced_targets']=False
    descriptions=[]
    for source in sources:
        path=Path(source);d=json.loads((path/'dataset.json').read_text());source_c=load_config(path/'config.yaml')
        if d['preprocessing']!=fingerprint(c):raise ValueError('Input/control contract differs')
        for key in ('vehicle','reward','layout'):
            if source_c[key]!=c[key]:raise ValueError(f'Different physical {key} in {source}')
        descriptions.append((path,d))
    (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
    report=dict(format=1,source='truth',reference_not_rl=True,preprocessing=fingerprint(c),splits={},
        config_sha256=hashlib.sha256((root/'config.yaml').read_bytes()).hexdigest(),
        sources=[dict(path=str(p.resolve()),manifest_sha256=hashlib.sha256((p/'dataset.json').read_bytes()).hexdigest()) for p,_ in descriptions])
    for split in ('train','dev'):
        arrays={};episodes=[]
        for path,d in descriptions:
            file=path/f'{split}.npz'
            if hashlib.sha256(file.read_bytes()).hexdigest()!=d['splits'][split]['sha256']:raise ValueError('Source dataset hash changed')
            with np.load(file) as data:
                for key in data.files:
                    value=data[key].copy()
                    if key=='episode_ids':value+=len(episodes)
                    arrays.setdefault(key,[]).append(value)
            episodes.extend([row|dict(sample_origin=str(path.resolve()),source_episode=index)
                             for index,row in enumerate(d['splits'][split]['episodes'])])
        joined={k:np.concatenate(v) for k,v in arrays.items()};file=root/f'{split}.npz'
        np.savez_compressed(file,**joined)
        report['splits'][split]=dict(episodes=episodes,samples=len(joined['observations']),
                                    sha256=hashlib.sha256(file.read_bytes()).hexdigest())
    write_json(root/'dataset.json',report);return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',required=True)
    p.add_argument('--sources',nargs='+',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    r=merge(load_config(a.config),a.sources,a.output)
    print({k:dict(episodes=len(v['episodes']),samples=v['samples']) for k,v in r['splits'].items()})


if __name__=='__main__':main()
