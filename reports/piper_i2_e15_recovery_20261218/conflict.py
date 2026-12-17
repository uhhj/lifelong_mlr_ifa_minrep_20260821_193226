"""Diagnostic only. Contrast possible previous targets on identical observations."""
import json,numpy as np
from pathlib import Path
z=np.load('field_private.npz')
rows=json.loads(Path('comparison.json').read_text())['new']
def diagnose(i,r):
    pred=z[f'new{i}'].argmax(-1)
    g=z[f'g{i}']
    goals=np.full(len(g),55)
    for j,x in r['changes']:goals[j:]=x
    prev=np.r_[55,goals[:-1]]
    def compare(lo,hi):
        both=(pred[:,2]==0)&(pred[:,0]==2)
        changes=(goals==5)&(prev==55)
        return [int(np.sum(test[lo:hi]))for test in (both,changes,both&changes)]
    result=dict(approach=compare(0,r['pre']))
    if i>=3:
        u,v,x,y,b=map(int,(np.flatnonzero(np.diff(g))+1)[:5])
        for key,j,end in [('handle',v,x),('cube',y,b)]:
            if not r[key]['qualified']:continue
            stop=min(end,j+45)
            reopened=np.flatnonzero((prev[j:stop]==55)&(goals[j:stop]!=55))
            result[key]=None
            if len(reopened):
                n=j+int(reopened[0])
                k=int(goals[n]==30)
                result[key]=dict(offset=n-j,target=int(goals[n]),if_already_closed=int(pred[n,k]),
                    close_score=round(float(z[f'new{i}'][n,2,0]),4),
                    open_score=round(float(z[f'new{i}'][n,k,2]),4))
    return result
out=[diagnose(i,r) for i,r in enumerate(rows)]
Path('diagnostic.json').write_text(json.dumps(out,indent=1)+'\n')
print('ok')
