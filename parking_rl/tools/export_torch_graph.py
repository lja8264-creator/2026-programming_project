"""Trace the loaded SB3 PyTorch policy directly into TensorBoard Graphs.

The zero tensor supplies the input shape only, not a sensor observation or reward.
VecNormalize, action clipping and vehicle controls live outside this policy graph.
"""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from stable_baselines3 import PPO
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

class DeterministicPolicy(torch.nn.Module):
    def __init__(self,policy):
        super().__init__();self.policy=policy
    def forward(self,observation):
        actions,values,_=self.policy(observation,deterministic=True)
        return actions,values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',default='rear_parking/configs/ppo_map_catalog_v4/warm_start')
    p.add_argument('--output',default='logs/parking_network/original_policy_v4')
    a=p.parse_args();bundle=Path(a.bundle);output=Path(a.output)
    if output.exists():raise SystemExit('Use a new output directory to preserve previous graph events')
    model=PPO.load(bundle/'model.zip',device='cpu');model.policy.set_training_mode(False)
    before={k:v.clone() for k,v in model.policy.state_dict().items()}
    wrapper=DeterministicPolicy(model.policy).eval()
    example=torch.zeros((1,*model.observation_space.shape),dtype=torch.float32)
    with SummaryWriter(str(output)) as writer,torch.no_grad():
        writer.add_graph(wrapper,example)
    assert all(torch.equal(before[k],v) for k,v in model.policy.state_dict().items())
    events=EventAccumulator(str(output));events.Reload();graph=events.Graph()
    assert len(graph.node)>0
    provenance=dict(source=str(bundle.resolve()),model_sha256=hashlib.sha256((bundle/'model.zip').read_bytes()).hexdigest(),
        graph_source='torch.utils.tensorboard.SummaryWriter.add_graph on original loaded policy.forward(deterministic=True)',
        graph_nodes=len(graph.node),parameters=sum(x.numel() for x in model.policy.parameters()),
        trace_input='Zero tensor for shape tracing only; no training episodes or rewards generated',
        external_operations=['VecNormalize preprocessing','action clipping/scaling','gear/speed/safety controller'])
    (output/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps(provenance,indent=2))

if __name__=='__main__':main()
