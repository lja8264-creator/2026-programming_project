"""Activate a paired-evaluation-qualified repair with continuous PPO retention."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
from parking_rl.env import load_config
from parking_rl.fresh_multimap_training import write_config,launch
from parking_rl.learning import write_json,load_policy
from parking_rl.guarded_ppo import ActorUpdateGuard


def retain_braking_probes(config,examples,root,reference):
    """Protect learned braking on verified training completions, not test cases."""
    with np.load(config['training']['stability_guard']['dataset']) as z:
        previous={k:z[k].copy()for k in ('observations','actions','sampling_weights','terminal_stop')}
    with np.load(examples) as z:
        raw,actions,weights=(z[k].copy()for k in ('observations','actions','sampling_weights'))
    c=config['vehicle'];sim=config['simulation'];a=np.arctan2(raw[:,2],raw[:,3]);cs=np.cos(a);sn=np.sin(a)
    gx,gy=raw[:,0]*12,raw[:,1]*12
    x,y=-(gx*cs+gy*sn),gx*sn-gy*cs
    catalog=json.loads(Path(config['multimap_training']['catalog']).read_text())
    widths=[b.get('boundary_line_width',0.) for e in catalog['entries'] if e['split']=='train'
            for b in json.loads(Path(e['path']).read_text())['layout']['bays']]
    margin=sim['containment_margin']+max(widths,default=0.)/2
    inside=np.ones(len(raw),bool)
    for front in (c['front'],-c['rear']):
        for side in (-c['width']/2,c['width']/2):
            bx=x-(c['front']-c['rear'])/2+front*cs+side*sn
            by=y-front*sn+side*cs
            inside &= (abs(bx)<=raw[:,5]*5-margin)&(abs(by)<=raw[:,4]*3-margin)
    stop=int(np.argmin(abs(np.array(sim['action_encoding']['speed']))))
    eligible=np.flatnonzero(inside&(np.hypot(x,y)<=sim['success_position'])&
                           (abs(a)<=sim['success_angle'])&(actions[:,1]==stop))
    if not len(eligible):raise ValueError('No verified braking probes')
    rng=np.random.default_rng(25112591);w=weights[eligible];w/=w.sum()
    chosen=rng.choice(eligible,min(768,len(eligible)),replace=False,p=w)
    path=root/'stability_probes.npz'
    np.savez_compressed(path,observations=np.concatenate([previous['observations'],raw[chosen]]),
        actions=np.concatenate([previous['actions'],actions[chosen]]),
        terminal_stop=np.r_[previous['terminal_stop'],np.ones(len(chosen),bool)],
        sampling_weights=np.r_[previous['sampling_weights']/previous['sampling_weights'].sum()*.8,
                              weights[chosen]/weights[chosen].sum()*.2])
    config['training']['stability_guard'].update(dataset=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        reference=str(reference),reference_stop_min_probability=0.)
    write_json(root/'braking_probe_audit.json',dict(added=len(chosen),source=str(examples),
        training_only=True,full_body_containment_checked=True,reference=str(reference)))


def audit_metrics(path):
    rows=json.loads(Path(path).read_text())
    return dict(attempts=len(rows),
        parallel_success=sum(r['style']=='parallel' and r['reason']=='success' and not r['crossings'] for r in rows),
        other_success=sum(r['style']!='parallel' and r['reason']=='success' and not r['crossings'] for r in rows),
        switches=sum(r['switches'] for r in rows),
        ready_failures=sum(r['ready_steps']>0 and r['reason']!='success' for r in rows))


def main():
    p=argparse.ArgumentParser();p.add_argument('candidate');p.add_argument('audit');p.add_argument('bank');p.add_argument('project')
    p.add_argument('--repair-examples')
    a=p.parse_args();candidate=Path(a.candidate).resolve();root=Path(a.project).resolve()
    repair=Path(a.audit).resolve().parent;old=repair.parent/'direction_recovery_20261124'
    baseline=audit_metrics(repair/'baseline_current_level.json');current=audit_metrics(a.audit)
    assert current['attempts']==baseline['attempts']==108
    assert current['parallel_success']>baseline['parallel_success']
    assert current['other_success']>=baseline['other_success']
    assert current['switches']<baseline['switches']
    assert current['ready_failures']<=baseline['ready_failures']
    c=load_config(candidate/'config.yaml');previous_guard_config=copy.deepcopy(c)
    original=load_config(old/'continuous/round_944/final/config.yaml')
    assert c['vehicle']==original['vehicle'] and c['simulation']==original['simulation']
    root.mkdir(parents=True,exist_ok=False)
    arrays=[]
    inherited=load_config(repair/'entrance_v5/initial/config.yaml')
    new_examples=Path(a.repair_examples).resolve() if a.repair_examples else candidate.parent/'training.npz'
    for path,share in [(Path(inherited['training']['stability_guard']['extra_imitation']['dataset']),.3),
                       (new_examples,.7)]:
        with np.load(path) as z:x,y,w=(z[k].copy()for k in ('observations','actions','sampling_weights'))
        arrays.append((x,y,w/w.sum()*share))
    dataset=root/'mixed_training.npz'
    np.savez_compressed(dataset,observations=np.concatenate([x[0]for x in arrays]),
        actions=np.concatenate([x[1]for x in arrays]),sampling_weights=np.concatenate([x[2]for x in arrays]))
    c['training']['stability_guard']['extra_imitation']=dict(dataset=str(dataset),sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),batch_fraction=.55)
    retain_braking_probes(c,new_examples,root,candidate)
    model,norm=load_policy(candidate,c)
    old_guard=ActorUpdateGuard(model,previous_guard_config,norm);new_guard=ActorUpdateGuard(model,c,norm)
    assert bool(new_guard.fixed_stops[:len(old_guard.fixed_stops)][old_guard.fixed_stops].all())
    assert not bool(((new_guard.probabilities(model.policy)[1].argmax(1)!=new_guard.stop_index)&new_guard.fixed_stops).any())
    write_json(root/'guard_retention_check.json',dict(previous_protected_stops=int(old_guard.fixed_stops.sum()),
        protected_stops=int(new_guard.fixed_stops.sum()),all_previous_stops_retained=True,initial_violations=0))
    if norm:norm.close()
    c['training'].update(seed=25112552,checkpoint_every=8192,
        controller_evaluation=dict(quick_every_rounds=8,full_every_rounds=16,legacy_every_rounds=80),
        maneuver_retention=dict(manifest=str(repair/'maneuver_validation.json'),reference_bundle=str(candidate),
            reference_metrics=current,allowed_success_loss_per_family=1,maximum_switch_ratio=1.25))
    c['multimap_training']['maneuver_quality']=dict(position_tolerance_m=.18,yaw_tolerance_deg=1.,cycle_cost=1.,missed_stop_cost=4.,free_repeats=2)
    bank=Path(a.bank).resolve()
    c['multimap_training']['successful_start_replay']=dict(path=str(bank),sha256=hashlib.sha256(bank.read_bytes()).hexdigest(),
        probability=.3,position_m=.08,yaw_deg=2.)
    c['multimap_training'].update(start_stage=2,entry_mix_level=0,parallel_alignment_level=2)
    write_config(root/'config.yaml',c)
    legacy=load_config(old/'legacy_config.yaml');legacy.setdefault('observation',{})['target_entrance']=True
    write_config(root/'legacy_config.yaml',legacy)
    for name in ('legacy_reference.json','validation_manifests.json'):shutil.copy2(old/name,root/name)
    write_json(root/'pilot_comparison.json',dict(selected=str(candidate),baseline=baseline,candidate=current,
        audit=str(Path(a.audit).resolve()),scope='Verified repair continuation, not a fresh-weight initialization',
        gear_actions_unrestricted=True,unchanged_vehicle_and_simulation=True))
    controller=root/'continuous';controller.mkdir()
    write_json(controller/'auto_status.json',dict(phase='prepared',resume=str(candidate),profile=2,history=[],
        stage_best={},parallel_alignment_level=2,entry_mix_level=0))
    launch(root)


if __name__=='__main__':main()
