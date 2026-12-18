"""Export actual frozen PPO weights to an offline interactive connection view."""
import hashlib
import json
from html import escape
from pathlib import Path
import torch
from stable_baselines3 import PPO
from parking_rl.env import load_config
from parking_rl.learning import observation_contract

root=Path(__file__).resolve().parents[1]
bundle=root/'configs/ppo_map_catalog_v4/warm_start'
model=PPO.load(bundle/'model.zip',device='cpu')
model.policy.set_training_mode(False)
_,names=observation_contract(load_config(bundle/'config.yaml'))
def layers(sequence,head):
    return [dict(weight=m.weight.detach().cpu().tolist(),bias=m.bias.detach().cpu().tolist())
            for m in [*sequence,head] if isinstance(m,torch.nn.Linear)]
data=dict(model='ppo_map_catalog_v4/warm_start',sha256=hashlib.sha256((bundle/'model.zip').read_bytes()).hexdigest(),
          parameters=sum(p.numel() for p in model.policy.parameters()),inputs=names,
          actor=layers(model.policy.mlp_extractor.policy_net,model.policy.action_net),
          critic=layers(model.policy.mlp_extractor.value_net,model.policy.value_net))
folder=root/'reports/neural-network'
text=(folder/'parking-network.template.html').read_text()
text=text.replace('__PARKING_NETWORK_DATA__',json.dumps(data,separators=(',',':'),ensure_ascii=False).replace('</','<\\/'))
# A real SVG fallback makes the network visible before JavaScript starts.
# Derive every edge and node from the loaded tensors, including the faint edges.
sizes=[len(names)]+[len(x['weight']) for x in data['actor']]
def xy(layer,index):return (24+layer*688/3,74+(index+.5)*488/sizes[layer])
paths=[];highlight=[];nodes=[]
for layer,linear in enumerate(data['actor']):
    for to,row in enumerate(linear['weight']):
        for source,value in enumerate(row):
            x,y=xy(layer,source);xx,yy=xy(layer+1,to)
            segment=f'M{x:.1f},{y:.1f}L{xx:.1f},{yy:.1f}'
            paths.append(segment)
            if (layer==0 and to==0) or (layer==1 and source==0):
                cls='pn-pos' if value>=0 else 'pn-neg'
                dash='' if value>=0 else ' stroke-dasharray="3 3"'
                highlight.append(f'<path d="{segment}" class="{cls}" fill="none" opacity=".65" stroke-width="{.5+min(abs(value),1)*2:.2f}"{dash}/>')
labels=[]
for layer,size in enumerate(sizes):
    x,_=xy(layer,0)
    anchor='start' if layer==0 else 'end' if layer==3 else 'middle'
    label=['입력','은닉 1','은닉 2','출력'][layer]
    labels.append(f'<text x="{x:.1f}" y="26" text-anchor="{anchor}">{label}</text><text x="{x:.1f}" y="47" text-anchor="{anchor}">{size}개</text>')
    for index in range(size):
        x,y=xy(layer,index);selected=layer==1 and index==0
        label=names[index] if layer==0 else f'{layer}층 뉴런 {index+1}'
        nodes.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{5 if selected else 2.8}" class="{"pn-selected" if selected else "pn-node"}" data-layer="{layer}" data-neuron="{index}"><title>{escape(label)}</title></circle>')
static=''.join(labels)+'<path class="pn-edge" opacity=".055" stroke-width=".6" d="'+''.join(paths)+'"/>'+''.join(highlight)+''.join(nodes)
text=text.replace('__PARKING_NETWORK_STATIC__',static)
output=folder/'parking-network.html';output.write_text(text)
assert len(names)==61 and data['parameters']==16453
assert output.stat().st_size<1_000_000
print(output,output.stat().st_size,'bytes',data['sha256'])
