"""Read-only audit of real demonstration samples and representative full replays."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from .bootstrap import exclusions,pose_key,discounted_returns
from .env import ParkingEnv,load_config
from .learning import fingerprint,write_json
from .aisle_starts import start_distances,valid_aisle_start,valid_start_distance


def verify(directory,manifests):
    root=Path(directory);report=json.loads((root/'dataset.json').read_text());c=load_config(root/'config.yaml')
    assert report['preprocessing']==fingerprint(c)
    assert hashlib.sha256((root/'config.yaml').read_bytes()).hexdigest()==report['config_sha256']
    if report.get('reference_plan_sha256'):
        assert hashlib.sha256((root/'reference_plan.json').read_bytes()).hexdigest()==report['reference_plan_sha256']
    forbidden_seeds,forbidden_poses,_=exclusions(manifests);seen_seeds=set();seen_poses=set()
    result=dict(scope='Actual demonstration data, independent train/dev episodes; no learned-policy success claim',splits={})
    e=ParkingEnv(c)
    try:
        for split in ('train','dev'):
            desc=report['splits'][split];path=root/f'{split}.npz'
            assert hashlib.sha256(path.read_bytes()).hexdigest()==desc['sha256']
            with np.load(path) as z:data={k:z[k].copy() for k in z.files}
            assert len(data['observations'])==desc['samples']
            assert all(np.isfinite(x).all() for x in data.values())
            assert data['observations'].shape[1]==len(fingerprint(c)['names'])
            assert data['actions'].shape==(desc['samples'],2) and np.max(abs(data['actions']))<=1
            replays=0;replayed=set();distances=[]
            for ordinal,episode in enumerate(desc['episodes']):
                seed=episode['seed'];key=pose_key(episode['initial'])
                assert seed not in forbidden_seeds|seen_seeds and key not in forbidden_poses|seen_poses
                seen_seeds.add(seed);seen_poses.add(key)
                assert episode['line_crossings']==0 and episode['line_contact_seconds']==0
                indices=np.flatnonzero(data['episode_ids']==ordinal)
                assert len(indices)==episode['steps'] and np.all(np.diff(indices)==1)
                rewards=data['rewards'][indices];prefix=episode.get('recovery_prefix',[])
                assert np.allclose(data['returns'][indices],discounted_returns(rewards,c['training']['gamma']),atol=2e-5)
                assert abs(float(rewards.sum(dtype=np.float64))+sum(x['reward'] for x in prefix)-episode['episode_return'])<1e-4
                bay_index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==episode['target_id'])
                start_kind=episode.get('start_kind','aisle' if episode['kind'] in ('aisle','recovery') else 'curriculum')
                obs,_=e.reset(seed=seed,options=dict(stage=3,bay_index=bay_index,state=episode['initial'],start_kind=start_kind))
                distance,gap=start_distances(e.state,e.bay,e.c);distances.append(distance)
                if start_kind=='aisle':assert valid_aisle_start(e.state,c) and valid_start_distance(e.state,e.bay,c)
                restart=episode.get('reference_restart') or {}
                # Audit correction sources and late guided bursts, not just the
                # first clean base episode for each target after concatenation.
                variant=restart.get('guided_expert_steps',restart.get('phase','base'))
                group=(episode['target_id'],episode['kind'],episode.get('sample_origin'),variant)
                if group in replayed:continue
                replayed.add(group)
                for transition in prefix:
                    obs,reward,term,trunc,info=e.step(transition['action'])
                    assert abs(reward-transition['reward'])<1e-6 and not (term or trunc)
                    assert np.allclose(list(info['state'].values()),list(transition['state'].values()),atol=1e-6)
                for index in indices:
                    assert np.allclose(obs,data['observations'][index],atol=1e-6)
                    obs,reward,term,trunc,info=e.step(data['actions'][index])
                    assert abs(reward-float(data['rewards'][index]))<1e-5
                assert term and not trunc and info['reason']=='success' and info['line_crossings']==0
                replays+=1
            targets=dict(Counter(x['target_id'] for x in desc['episodes']))
            if c['bootstrap'].get('balanced_targets',False):
                assert set(targets)==set(c['simulation']['aisle_start']['target_ids'])
                assert max(targets.values())-min(targets.values())<=1
            result['splits'][split]=dict(episodes=len(desc['episodes']),samples=desc['samples'],target_counts=targets,
                full_replays=replays,min_goal_distance_m=min(distances),max_goal_distance_m=max(distances),
                hashes_verified=True,returns_verified=True,disjoint_from_all_manifests=True)
    finally:e.close()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',required=True)
    p.add_argument('--manifests',default='rear_parking/configs');p.add_argument('--output',required=True);a=p.parse_args()
    result=verify(a.dataset,a.manifests);write_json(a.output,result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
