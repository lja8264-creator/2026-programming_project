"""PPO controls the entire parking manoeuvre. Offline only; no path follower.

Start poses are sampled, never executed as a route. All actions, including
turning and gear changes, come from PPO through the existing vehicle actuator.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import yaml
from .env import ParkingEnv, load_config
from .geometry import rotation, wrap
from .learning import evaluate, fingerprint, fixed_cases, load_policy, train, write_json
from .morai_current_start import snapshot_start
from .morai_targets import read_catalog
from .ppo_setup import SETUP_CATALOG


class DirectParkingEnv(ParkingEnv):
    """Only reset distribution changes. Ordinary observations/reward/actuators."""
    def set_worker_index(self,index,count):
        self.worker_index=int(index);self.worker_count=int(count);self.scenario_cursor=0

    def scenario_groups(self,target_ids=None,start_kinds=None):
        groups={}
        for row in self.config['direct_ppo']['training_starts']:
            if target_ids is not None and self.config['layout']['bays'][row['bay_index']]['id']not in target_ids:continue
            if start_kinds is not None and row['start_kind'] not in start_kinds:continue
            groups.setdefault(row['bay_index'],{}).setdefault(row['start_kind'],[]).append(row)
        targets=sorted(groups)
        if not targets:return []
        ordered=[]
        for offset in range(max(len(groups[target]) for target in targets)):
            for rank,target in enumerate(targets):
                names=sorted(groups[target])
                if offset<len(names):ordered.append(groups[target][names[(rank+offset)%len(names)]])
        return ordered

    def reset(self, *, seed=None, options=None):
        self.apply_training_reset()
        if options is not None and 'state' in options:
            if self.config['direct_ppo'].get('scenario_worker_pools') or self.config['direct_ppo'].get('scenario_worker_buckets'):self.training_pool='validation'
            return super().reset(seed=seed, options=options)
        # Initialize the ordinary Gym RNG once, then preserve its stream.
        if seed is not None or self._np_random is None:
            import gymnasium as gym
            gym.Env.reset(self, seed=seed)
            self.scenario_cursor=0
        bank=self.config['direct_ppo']['training_starts']
        if not bank:raise ValueError('Empty PPO training start bank')
        pools=self.config['direct_ppo'].get('scenario_worker_pools')
        buckets=self.config['direct_ppo'].get('scenario_worker_buckets')
        if buckets:
            counts=[b['workers'] for b in buckets]
            if any(not isinstance(n,int) or n<=0 for n in counts) or len({b['name'] for b in buckets})!=len(buckets):
                raise ValueError('Invalid scenario worker buckets')
            index=getattr(self,'worker_index',0);count=getattr(self,'worker_count',1);cursor=getattr(self,'scenario_cursor',0)
            total=sum(counts)
            if count!=1 and count!=total:raise ValueError('Worker count differs from explicit scenario allocation')
            slot=cursor%total if count==1 else index;left=0
            for bucket_index,(bucket,n) in enumerate(zip(buckets,counts)):
                if left<=slot<left+n:break
                left+=n
            else:raise ValueError('Worker outside scenario allocation')
            local_index=0 if count==1 else slot-left;local_count=1 if count==1 else n
            pool_cursor=cursor//total if count==1 else cursor
            self.training_pool=bucket['name']
            if not hasattr(self,'_bucket_groups'):self._bucket_groups={}
            if bucket_index not in self._bucket_groups:
                self._bucket_groups[bucket_index]=self.scenario_groups(set(bucket['target_ids']),
                    set(bucket['start_kinds']) if bucket.get('start_kinds') else None)
            groups=self._bucket_groups[bucket_index]
            if not groups:raise ValueError('Empty scenario worker bucket')
            offset=int(self.config['direct_ppo'].get('scenario_round_offset',0))
            bank=groups[(local_index*len(groups)//local_count+pool_cursor+offset)%len(groups)]
            self.scenario_cursor=cursor+1
        elif pools:
            if len(pools)!=2 or set(pools[0]['target_ids'])&set(pools[1]['target_ids']):
                raise ValueError('Training worker pools must be separate focus/rehearsal groups')
            index=getattr(self,'worker_index',0);count=getattr(self,'worker_count',1);cursor=getattr(self,'scenario_cursor',0)
            if count==1:pool_index=cursor%2;local_index=0;local_count=1;pool_cursor=cursor//2
            else:
                fraction=float(self.config['direct_ppo'].get('focus_worker_fraction',.5))
                if not 0<fraction<1:raise ValueError('Training focus worker fraction must be between zero and one')
                split=(max(1,count//2) if 'focus_worker_fraction' not in self.config['direct_ppo'] else
                    min(count-1,max(1,round(count*fraction))))
                pool_index=int(index>=split)
                local_index=index if pool_index==0 else index-split
                local_count=split if pool_index==0 else count-split;pool_cursor=cursor
            pool=pools[pool_index];self.training_pool=pool['name']
            if not hasattr(self,'_pool_groups'):self._pool_groups={}
            if pool_index not in self._pool_groups:
                self._pool_groups[pool_index]=self.scenario_groups(set(pool['target_ids']))
            groups=self._pool_groups[pool_index]
            if not groups:raise ValueError('Empty training worker pool')
            # Spread initial workers across different bays, then cycle every group.
            offset=int(self.config['direct_ppo'].get('scenario_round_offset',0))
            group=(local_index*len(groups)//local_count+pool_cursor+offset)%len(groups)
            bank=groups[group];self.scenario_cursor=cursor+1
        elif self.config['direct_ppo'].get('balanced_scenarios',False):
            if not hasattr(self,'_scenario_groups'):self._scenario_groups=self.scenario_groups()
            cursor=getattr(self,'scenario_cursor',0)
            group=(getattr(self,'worker_index',0)+cursor*getattr(self,'worker_count',1))%len(self._scenario_groups)
            bank=self._scenario_groups[group];self.scenario_cursor=cursor+1
        selected=copy.deepcopy(bank[int(self.np_random.integers(len(bank)))])
        selected.update(options or {})
        return super().reset(seed=None, options=selected)

    def info(self,reason,terms):
        result=super().info(reason,terms)
        if self.config.get('direct_ppo',{}).get('scenario_worker_pools') or self.config.get('direct_ppo',{}).get('scenario_worker_buckets'):
            result['training_pool']=getattr(self,'training_pool','validation')
        return result


def build(snapshot, output, catalog=SETUP_CATALOG, target='angled_04', count=96):
    if count<12:raise ValueError('At least 12 training starts required')
    root=Path(output)
    if root.exists():raise ValueError('Preserve previous experiments: use a new output')
    spec=read_catalog(catalog)[target]
    c=load_config(spec['scene_config']);source=Path(spec['rear_model']).resolve()
    old=load_config(source/'config.yaml')
    # The live scene appends rays for its legacy planner; the rear actor uses
    # the original 45 inputs. Keep physical drivable checks, restore actor schema.
    c['observation']=copy.deepcopy(old.get('observation',{}))
    c['reward']=copy.deepcopy(old['reward'])
    if fingerprint(c)!=fingerprint(old) or c['vehicle']!=old['vehicle']:
        raise ValueError('Direct adaptation must keep the source vehicle and observation contract')
    snapshot_data=json.loads(Path(snapshot).read_text())
    measured,_=snapshot_start(snapshot_data,c)
    target_index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==target)
    env=ParkingEnv(c)
    env.reset(options=dict(stage=3,bay_index=target_index,state=measured))
    anchor=np.r_[(env.state.pose()[:2]-env.goal[:2])@rotation(env.goal[2]),wrap(env.state.yaw-env.goal[2])]
    entry=np.asarray(json.loads(Path(spec['bank']).read_text())['local_pose'])
    # Preserve optimizer settings and reward. Operational logging is separate.
    c['training']=copy.deepcopy(old['training'])
    c['training'].update(curriculum=False,freeze_obs_normalization=True,
        checkpoint_every=4096,eval_every=4096,eval_episodes=12)
    c['training'].pop('stop_file',None)
    c['training'].pop('resume_timestep_floor',None)
    c.pop('auto_training',None)
    c['simulation']['stage']=3
    root.mkdir(parents=True)
    def options(local, bay_index, gear):
        env.reset(seed=11,options=dict(stage=3,bay_index=bay_index,state=measured))
        xy=env.goal[:2]+rotation(env.goal[2])@local[:2]
        state=dict(x=float(xy[0]),y=float(xy[1]),yaw=wrap(float(env.goal[2]+local[2])),
            speed=0.,steer=0.,gear=int(gear))
        item=dict(stage=3,bay_index=bay_index,state=state,start_kind='direct_ppo')
        env.reset(seed=11,options=item)  # reject collision/outside, never relax geometry
        return item
    # One target's scene first; the declared scope is not unseen-bay generalisation.
    def sample(seed, size, validation=False):
        rng=np.random.default_rng(seed);rows=[];attempts=0
        while len(rows)<size and attempts<size*100:
            attempts+=1
            bucket=len(rows)%3
            fraction=0. if bucket==0 else 1. if bucket==1 else rng.uniform(.05,.95)
            local=entry+(anchor-entry)*fraction
            local[:2]+=rng.uniform(-.45,.45,2) if fraction else rng.uniform(-.08,.08,2)
            local[2]=wrap(local[2]+rng.uniform(-math.radians(12),math.radians(12))) if fraction else wrap(local[2]+rng.uniform(-.025,.025))
            try:item=options(local,target_index,rng.choice([-1,1]))
            except ValueError:continue
            rows.append(item)
        if len(rows)!=size:raise ValueError('Cannot generate enough valid full-body starts')
        return rows
    try:
        starts=sample(76010001,count)
        validation=sample(76020001,11,True)
        # Exact measured start is evaluation-only, never a training reset.
        validation.insert(0,dict(stage=3,bay_index=target_index,state=measured,start_kind='measured_direct_ppo'))
        heldout=sample(76030001,12,True)
        def signatures(rows):return {json.dumps(x,sort_keys=True) for x in rows}
        if signatures(starts)&(signatures(validation)|signatures(heldout)) or signatures(validation)&signatures(heldout):
            raise ValueError('Train/evaluation start overlap')
        c['direct_ppo']=dict(training_starts=starts,target_id=target,source_bundle=str(source),
            scope='One surveyed bay; varied full-episode starts including measured-start neighbourhood; no planner inputs or actions',
            snapshot=str(Path(snapshot).resolve()),anchor_local_pose=anchor.tolist(),
            action_controller='PPO from first step through termination',live_deployment_accepted=False)
        (root/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
        for split,rows in [('validation',validation),('held_out',heldout)]:
            write_json(root/(split+'.json'),dict(split=split,scope=c['direct_ppo']['scope'],cases=[
                dict(name=f'{split}_{i:02d}',seed=76040000+i+(100 if split=='held_out' else 0),stage=3,options=row)
                for i,row in enumerate(rows)]))
        write_json(root/'provenance.json',dict(source_bundle=str(source),target=target,training_starts=len(starts),
            validation_starts=len(validation),held_out_starts=len(heldout),reward_unchanged=c['reward']==old['reward'],
            vehicle_unchanged=c['vehicle']==old['vehicle'],preprocessing_unchanged=fingerprint(c)==fingerprint(old),
            algorithm_settings_unchanged=all(c['training'].get(k)==old['training'].get(k) for k in
                ['learning_rate','n_steps','batch_size','n_epochs','gamma','gae_lambda','ent_coef','target_kl']),
            generated_start_poses_only=True,generated_rewards=False,commands_sent=False))
        return c
    finally:env.close()


def assess(config, bundle, cases, output):
    root=Path(output)
    if root.exists():raise ValueError('Use a new evaluation output')
    c=load_config(config);model,norm=load_policy(bundle,c)
    count=norm.obs_rms.count if norm is not None else None
    try:
        factory=ParkingEnv
        if 'live_speed_deadband_mps' in c.get('direct_ppo',{}):
            from .direct_live import LiveParkingEnv
            factory=LiveParkingEnv
        result=evaluate(model,c,fixed_cases(cases),norm,record=root/'trajectories',env_factory=factory)
        result['execution_deadband_override']=c.get('direct_ppo',{}).get('live_speed_deadband_mps')
        result.update(commands_sent=False,controller='PPO_ONLY',path_controller_used=False,
            normalization_unchanged=norm is None or norm.obs_rms.count==count,
            deployment_accepted=False,scope='Offline only; shared command cap and boundary constraints, not MORAI certification' if c['simulation'].get('command_speed_cap_mps') else 'Offline only; unrestricted source action scale, not certified at MORAI low-speed command cap')
        write_json(root/'evaluation.json',result);return result
    finally:
        if norm is not None:norm.close()


def latest_bundle(path):
    """Read only completed checkpoint bundles, never a partial model write."""
    root=Path(path)
    if (root/'metadata.json').exists():return root
    selection=root/'selected_policy.json'
    if selection.exists():
        selected=json.loads(selection.read_text());bundle=Path(selected['bundle'])
        for name,digest in selected['sha256'].items():
            if hashlib.sha256((bundle/name).read_bytes()).hexdigest()!=digest:raise ValueError('Selected PPO checkpoint changed')
        return bundle
    candidates=[]
    for candidate in [root/'initial',root/'final',*root.glob('checkpoint_*')]:
        try:
            meta=json.loads((candidate/'metadata.json').read_text())
            if not (candidate/'model.zip').exists():continue
            if meta['normalization'] and not (candidate/'vecnormalize.pkl').exists():continue
            candidates.append((int(meta['timesteps']),candidate))
        except (FileNotFoundError,json.JSONDecodeError,KeyError):continue
    if not candidates:raise ValueError('No completed PPO checkpoint available')
    return max(candidates,key=lambda item:item[0])[1]


def preview(config,bundle,snapshot,target,output):
    """An actual actor rollout from a captured pose, even when it fails."""
    from .policy_deployment import resolve_deployment
    config,bundle=resolve_deployment(config,bundle,target)
    root=Path(output)
    if root.exists():raise ValueError('Use a new preview output')
    c=load_config(config);data=json.loads(Path(snapshot).read_text())
    state,_=snapshot_start(data,c)
    index=next(i for i,b in enumerate(c['layout']['bays']) if b['id']==target)
    root.mkdir(parents=True)
    case=dict(name='measured_start',stage=3,seed=76050001,
        options=dict(stage=3,bay_index=index,state=state,start_kind='measured_direct_ppo'))
    write_json(root/'cases.json',dict(split='validation',cases=[case]))
    chosen=latest_bundle(bundle)
    result=assess(config,chosen,root/'cases.json',root/'rollout')
    trajectory=root/'rollout/trajectories/measured_start.json'
    record=json.loads(trajectory.read_text())
    for row in record['steps']:row['controller']='ppo'
    write_json(trajectory,record)
    info=dict(status='ppo_preview',success=result['episodes'][0]['reason']=='success',
        reason=result['episodes'][0]['reason'],trajectory=str(trajectory),bundle=str(chosen),
        target_id=target,commands_sent=False,path_controller_used=False,
        scope='Offline PPO preview; no live deployment or moving-obstacle certification')
    write_json(root/'preview.json',info);return info


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    b=sub.add_parser('build');b.add_argument('--snapshot',required=True);b.add_argument('--output',required=True)
    b.add_argument('--target',default='angled_04');b.add_argument('--catalog',default=SETUP_CATALOG)
    t=sub.add_parser('train');t.add_argument('--config',required=True);t.add_argument('--output',required=True)
    t.add_argument('--validation',required=True);t.add_argument('--resume',required=True);t.add_argument('--steps',type=int,default=4096)
    e=sub.add_parser('evaluate')
    for key in ['config','bundle','cases','output']:e.add_argument('--'+key,required=True)
    v=sub.add_parser('preview')
    for key in ['config','bundle','snapshot','target','output']:v.add_argument('--'+key,required=True)
    a=p.parse_args()
    if a.mode=='build':build(a.snapshot,a.output,a.catalog,a.target);print('Created PPO-only experiment; no MORAI commands')
    elif a.mode=='train':
        if a.steps<=0:p.error('--steps must be positive')
        print(json.dumps(train(load_config(a.config),a.output,a.steps,a.validation,a.resume,env_factory=DirectParkingEnv),indent=2))
    elif a.mode=='preview':print(json.dumps(preview(a.config,a.bundle,a.snapshot,a.target,a.output),indent=2))
    else:print(json.dumps(assess(a.config,a.bundle,a.cases,a.output),indent=2))


if __name__=='__main__':main()
