"""Summarize peaks around reference grasp times and actual target changes."""
from pathlib import Path
import numpy as np
import json
import sys
sys.path.insert(0,sys.argv[1])
from i2_m6_motion import split_goal
z=np.load('field_private.npz')
phase=np.load(Path(sys.argv[2])/'phases_private.npz')
cases=[]
for i in range(8):
    p=z[f'three{i}']
    g=z[f'g{i}']
    rows=np.flatnonzero(np.diff(g))+1
    t=z[f't{i}']
    prev=55
    changes=[]
    for j,(h,k) in enumerate(zip(p.argmax(1),phase[str(i)])):
        x=split_goal(5,prev,int(k),30)if h==0 else 55 if h==2 else prev
        if x!=prev:changes.append([j,int(x),round(float(t[j]-t[rows[0]]),3)])
        prev=x
    peaks=[]
    for j,cnt in zip(rows[:(4 if i>=3 else 1)],(18,16,15,16)):
        cl=0 if g[j]!=55 else 2
        a=max(int(j)-15,0)
        b=int(j)+cnt
        h=int(p[a:b,cl].argmax())+a
        peaks.append(dict(offset=h-int(j),peak=round(float(p[h,cl]),4),hold=round(float(p[h,1]),4),
           wins=int(np.sum(p[a:b].argmax(1)==cl))))
    cases.append(dict(ref=rows[:5].tolist(),changes=changes,peaks=peaks))
Path('decisions.json').write_text(json.dumps(cases,allow_nan=False)+'\n')
print('done')
