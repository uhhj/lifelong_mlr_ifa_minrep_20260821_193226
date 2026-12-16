"""Re-tabulate pre-existing predictions on successful validation histories."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import numpy as np
from audit import eps,demo,ref,V,fk,show,read
from score import EP
import hashlib

def valid():
    out=[]
    files=read_json(V/'completed.json')['prediction_files']
    for ep in EP:
        file=V/('val_%03d.npz'%ep)
        assert hashlib.sha256(file.read_bytes()).hexdigest()==files[file.name]
        y=ref['q'].astype(float)+np.load(file)['point'].astype(float)*ref['units'].astype(float)
        counts={}
        for task in ('B1','I1'):
            eligible=opened=0
            for e in eps:
                if e['task']!=task:
                    continue
                q,a,_,mask,c,o,z,t=demo(e)
                p=y[ref['ep']==e['id']]
                k=o[o>c[0]][0]
                test=mask&(abs(t-t[k])<=.3)&(q[:,6]<40)
                eligible+=int(test.any())
                opened+=int(any(test & (p[:,6]>=50)))
            counts[task]=[opened,eligible]
        good=total=0
        for e in eps:
            if e['task']!='B3':
                continue
            q,a,_,mask,c,o,z,t=demo(e)
            if not len(c):
                continue
            p=y[ref['ep']==e['id']]
            dt=t-t[c[0]]
            test=mask&(dt>=.6)&(dt<=1.6)
            total+=int(test.sum())
            good+=int(sum(test&(p[:,6]<50)&((z-fk(p[:,:6])[0])[:,1]>1)))
        counts['B3']=[good,total]
        out.append(dict(epoch=ep,counts=counts))
    return out

def read_json(file):
    import json
    return json.loads(file.read_bytes())

if __name__=='__main__':
    show(valid())
