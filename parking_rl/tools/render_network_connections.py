"""Render actual saved PPO connections as a directly viewable PNG."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
root=Path(__file__).resolve().parents[1]
d=json.loads((root/'reports/neural-network/network-data.json').read_text())
plt.rcParams['font.family']='Noto Sans CJK JP'
fig,axes=plt.subplots(1,2,figsize=(13,8.5),facecolor='#f8fafc')
for ax,key,title in zip(axes,['actor','critic'],['행동망 Actor · 실제 주차 명령','가치망 Critic · 학습용 상태 평가']):
 layers=d[key]; sizes=[61]+[len(l['weight']) for l in layers]
 ys=[np.linspace(.06,.94,n) if n>2 else np.linspace(.4,.6,n) if n==2 else np.array([.5]) for n in sizes]
 segments=[]; chosen=[]; colors=[];widths=[]
 for j,l in enumerate(layers):
  w=np.array(l['weight'])
  for to in range(w.shape[0]):
   for fr in range(w.shape[1]):
    seg=[(j,ys[j][fr]),(j+1,ys[j+1][to])];segments.append(seg)
    if (j==0 and to==0) or (j==1 and fr==0):
     chosen.append(seg);colors.append('#0077b6' if w[to,fr]>=0 else '#e76f51');widths.append(.35+min(abs(w[to,fr]),1)*2)
 ax.add_collection(LineCollection(segments,colors='#64748b',linewidths=.35,alpha=.04))
 ax.add_collection(LineCollection(chosen,colors=colors,linewidths=widths,alpha=.65))
 for j,n in enumerate(sizes):
  ax.scatter(np.full(n,j),ys[j],s=9 if n>2 else 80,color='#25364c',zorder=3)
  ax.text(j,1.01,['입력','은닉 1','은닉 2','출력'][j]+'\n'+str(n)+'개',ha='center',va='bottom',fontsize=11)
 ax.scatter([1],[ys[1][0]],s=60,color='#0077b6',zorder=4)
 if key=='actor':
  ax.text(3,.32,'조향각 · 부호 있는 속도',ha='center',fontsize=10)
 else:ax.text(3,.43,'예상 누적 보상',ha='center',fontsize=10)
 ax.set_xlim(-.23,3.35);ax.set_ylim(0,1.17);ax.axis('off');ax.set_title(title,fontsize=14,pad=12)
fig.text(.5,.07,'각 점은 실제 뉴런 · 연결선은 저장된 가중치 · 파랑 (+), 주황 (−)\n은닉층 1의 첫 뉴런 연결을 강조 · 실시간 활성값이 아님',ha='center',fontsize=11)
fig.text(.5,.02,d['model']+' · 16,453 parameters · SHA256 '+d['sha256'][:16],ha='center',fontsize=9,color='#475569')
fig.subplots_adjust(left=.025,right=.985,top=.93,bottom=.13,wspace=.12)
p=root/'reports/neural-network/parking-network.png';fig.savefig(p,dpi=150);print(p)
