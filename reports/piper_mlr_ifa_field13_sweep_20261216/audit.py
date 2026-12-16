"""Read-only audit. Run from the corresponding policy console folder."""
import json
from pathlib import Path
from collections import Counter
import numpy as np
from i1_eef_ik import fk
P=Path.cwd()
L=P.parent/'policy_runs'
V=P.parent/'offline_training/mlr_val24_first_20261216_0781phqq'
FILES=[
  "20261216_212913_2899734_B3-MLR-IFA-E10-20261216",
  "20261216_213046_2900207_B3-MLR-IFA-E10-20261216",
  "20261216_213153_2900533_B3-MLR-IFA-E10-20261216",
  "20261216_213317_2901048_B3-MLR-IFA-E10-20261216",
  "20261216_213451_2901690_B3-MLR-IFA-E10-20261216",
  "20261216_213614_2902058_B1-MLR-IFA-E10-20261216",
  "20261216_213716_2902422_B1-MLR-IFA-E10-20261216",
  "20261216_213815_2902711_B1-MLR-IFA-E10-20261216",
  "20261216_214022_2903366_B1-MLR-IFA-E10-20261216",
  "20261216_214142_2903862_B1-MLR-IFA-E10-20261216",
  "20261216_214324_2904322_I1-MLR-IFA-E10-20261216",
  "20261216_214540_2905021_I1-MLR-IFA-E10-20261216",
  "20261216_214656_2905442_I1-MLR-IFA-E10-20261216"
]
ref=np.load(V/'reference.npz')
pred=np.load(V/'val_010.npz')
eps=json.loads((V/'inventory.json').read_bytes())['episodes']
def read(p):
    return [json.loads(x) for x in p.read_bytes().splitlines()]
def trial(i):
    f=L/(FILES[i-1]+'.jsonl')
    r=read(f)
    x=[e for e in r if e['event']=='prediction' and e.get('mode')=='execute']
    q,p,s,m=[np.asarray([e[k] for e in x]) for k in ['q','p','sent','measured_at_send']]
    return r,x,q,p,s,m,f
def show(obj):
    print(json.dumps(obj,ensure_ascii=False,default=lambda x:x.tolist(),allow_nan=False))
def demo(ep):
    idx=ref['ep']==ep['id']
    q,a,mask,row,ns=[ref[k][idx] for k in ('q','a','mask','row','ns')]
    p=q+pred['point'][idx]*ref['units']
    good=mask[1:] & mask[:-1] & (np.diff(row)==1)
    close=np.where(good & (a[:-1,6]>=50) & (a[1:,6]<50))[0]+1
    opens=np.where(good & (a[:-1,6]<50) & (a[1:,6]>=50))[0]+1
    return q,a,p,mask,close,opens,fk(q[:,:6])[0],(ns-ns[0])/1e9
def rnd(x,d=1):
    return np.round(np.asarray(x,float),d).tolist()
def starts(r):
    return next(e['mono_ns'] for e in r if e['event']=='start')
def elapsed(x,r):
    return (np.asarray([e['send_started_ns'] for e in x])-starts(r))/1e9
def change(s):
    return np.where(np.diff(s[:,6])!=0)[0]+1
def inputs(f):
    return {e['stamp']:e for e in read(f.with_suffix('')/'inputs.jsonl') if e['mode_at_query']=='execute'}
def reference():
    out={}
    for task in ('B1','I1','B3'):
        items=[]
        for e in eps:
            if e['task']!=task:
                continue
            q,a,p,mask,c,o,z,t=demo(e)
            if not len(c):
                continue
            j=c[0]
            k=o[o>j][0]
            l=np.argmin(abs(t-t[j]-1.0))
            items.append([*z[j],*z[k],q[j,6],q[k,6],q[l,6],z[j,1]-z[k,1],t[k]-t[j],p[j,6]<50,p[k,6]>=50,
                          np.min(q[j:k,6]),np.min(z[j:k,2])])
        out[task]=np.array(items)
    return out
refset=reference()
centers={task:np.median(rows,axis=0) for task,rows in refset.items()}
def phase(task,z,s,t):
    if task=='B3':
        j=change(s)[0]
        return 'pull',np.where((t>=t[j]+0.6)&(t<=t[j]+1.6))[0],centers[task][8]
    if len(change(s)):
        j=np.argmin(np.linalg.norm(z[:,:2]-centers[task][3:5],axis=1))
        return 'release',np.where(abs(t-t[j])<=0.3)[0],centers[task][7]
    j=np.argmin(np.linalg.norm(z-centers[task][:3],axis=1))
    return 'reach',np.where(abs(t-t[j])<=0.3)[0],centers[task][6]
