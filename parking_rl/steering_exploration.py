"""Relax inherited high-angle suppression in an offline warm start.

Only duplicate, lower-scored steering rows are eligible. Keeping their logits
strictly below the corresponding inherited endpoint proves that deterministic
commands are unchanged for every input, while stochastic PPO explores them.
No action is replaced, amplified or forced at rollout time.
"""
import copy
import hashlib
import math
from pathlib import Path
import numpy as np
import torch
from .env import load_config
from .learning import load_policy, save_bundle, write_json


def relax_prior(policy, config, *, inherited_degrees=36.25, gap=3.):
    if not math.isfinite(gap) or gap <= 0:
        raise ValueError('New steering logits must remain strictly below inherited endpoints')
    maximum=math.degrees(config['vehicle']['max_steer'])
    if not math.isfinite(inherited_degrees) or not 0 < inherited_degrees < maximum:
        raise ValueError('Invalid inherited steering limit')
    angles=np.asarray(config['simulation']['action_encoding']['steering'])*maximum
    extra=np.flatnonzero(np.abs(angles)>inherited_degrees+1e-5)
    if not len(extra):raise ValueError('No expanded steering actions')
    parents=[]
    for index in extra:
        parent=int(np.abs(angles-np.sign(angles[index])*inherited_degrees).argmin())
        if abs(angles[parent]-np.sign(angles[index])*inherited_degrees)>1e-5:
            raise ValueError('Inherited endpoint missing')
        parents.append(parent)
    heads=[('action_net',policy.action_net,None)]
    if hasattr(policy,'parallel_head'):
        if not policy.parallel_spec.get('separate_actor'):
            raise ValueError('Independent parallel actor required for the invariance proof')
        heads.append(('parallel_action_net',policy.parallel_action_net,policy.parallel_head[-1]))
    before=copy.deepcopy(policy.state_dict());plans=[]
    # Validate every branch before mutating anything. Never discard learned rows.
    for name,head,residual in heads:
        if not torch.equal(head.weight[extra],head.weight[parents]):
            raise ValueError('Expanded steering rows have learned distinct features: '+name)
        residual_gap=torch.zeros_like(head.bias[extra])
        if residual is not None:
            if not torch.equal(residual.weight[extra],residual.weight[parents]):
                raise ValueError('Expanded residual rows have learned distinct features')
            residual_gap=residual.bias[extra]-residual.bias[parents]
        old_gap=head.bias[extra]-head.bias[parents]+residual_gap
        if not bool(torch.all(old_gap < -gap)):
            raise ValueError('Requested prior would not relax the existing suppression')
        plans.append((name,head,residual_gap,old_gap.detach().cpu().tolist()))
    with torch.no_grad():
        for _,head,residual_gap,_ in plans:
            head.bias[extra]=head.bias[parents]-gap-residual_gap
    # All other parameters, including speeds, critics and residuals, stay exact.
    for name,value in policy.state_dict().items():
        if name in {n+'.bias'for n,_,_,_ in plans}:
            keep=np.setdiff1d(np.arange(len(value)),extra)
            assert torch.equal(value[keep],before[name][keep])
        else:assert torch.equal(value,before[name])
    return dict(new_angles_deg=angles[extra].tolist(),parent_indices=parents,
        changed_bias_indices=extra.tolist(),logit_gap=gap,
        previous_gaps={name:old_gap for name,_,_,old_gap in plans},
        deterministic_commands_preserved_for_all_inputs=True,
        proof='Each new logit is its inherited same-sign endpoint logit minus a strictly positive constant in every actor branch',
        speed_logits_and_critics_unchanged=True,optimizer_unchanged=True,
        conditional_extra_mass_per_endpoint=len(extra)/2*math.exp(-gap))


def prepare_bundle(source, config, output, *, gap=3.):
    source,output=Path(source),Path(output)
    if output.exists():raise ValueError('Preserve existing exploration bundles')
    model,norm=load_policy(source,config)
    try:
        report=relax_prior(model.policy,config,gap=gap)
        save_bundle(model,config,output,norm)
        report.update(source=str(source.resolve()),source_sha256=hashlib.sha256((source/'model.zip').read_bytes()).hexdigest(),
            source_timesteps=model.num_timesteps,normalization_unchanged=True,vehicle_commands_sent=False)
        write_json(output/'steering_exploration.json',report)
        return report
    finally:
        if norm is not None:norm.close()
