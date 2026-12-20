"""Read-only inheritance, provenance and split checks for an isolated I2 middle stage."""
from pathlib import Path
import json,sys,hashlib,os,time,math,copy,random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent
O=D.parent
PRIOR=O/'i2_steady_sustain_20261220'
sys.path.insert(0,str(PRIOR))
import common_stage as old
from common_stage import J,WD,S,INC,REF,STEADY,SUSTAIN,A23,RAW,SIDE,BAL,SPLITS,read,sha,load,digest,seed,py,fk,pos
RETAIN=PRIOR/'retain_step.pt'
C=WD.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
def pack(name,data):
    path=D/name;tmp=path.with_suffix('.temp')
    torch.save(data,tmp);tmp.replace(path)
    return sha(path)
def py(a):
    if isinstance(a,np.generic):return a.item()
    if isinstance(a,(np.ndarray,torch.Tensor)):return a.tolist()
    raise TypeError(type(a))
def save(name,obj):
    p=D/name
    t=p.with_suffix('.partial')
    t.write_text(json.dumps(obj,allow_nan=False,default=py,indent=1)+'\n')
    t.replace(p)

def audit():
    lock=read(D/'lock.json')
    actual={str(p.relative_to(S)):sha(p)for p in S.rglob('*')if p.is_file()and p.suffix in ('.py','.json') and '__pycache__'not in p.parts}
    assert actual==lock['station'] and len(actual)==201
    assert lock['parents']=={p.name:sha(p)for p in (STEADY,SUSTAIN,A23)}
    assert lock['parents']==dict(zip([STEADY.name,SUSTAIN.name,A23.name],[
      'cbc2749b82e3cb675c1e9d18e8bcbfc398f279899a337d19e4ef0c52c421b2f4',
      '5952c7579e2cbf429d1a7272a87e77e383500ca455b74975177a5a66fdc47f74',
      '051e009a5d1ebaa1b63da4834f5dd6980141841947b421dff111ea08083d8436']))
    assert lock['source']==sha(PRIOR/'offline_bundle.json')
    assert sha(RETAIN)=='f8fc20450a42314e50343077f7e0a12dcce6ec63d160a999fecf66b620689600'
    assert all(sha(O/name)==h for name,h in lock['base'].items())
    assert read(PRIOR/'offline_bundle.json')['pick']['epoch']==15
    js=read(J/'push_selection.json')
    assert js['name']=='A23' and js['epoch']==13 and sha(J/'A23.pt')==js['head']
    st,su=map(load,[STEADY,SUSTAIN])
    assert st['specialization']['updates']==1440 and su['specialization']['updates']==1560
    assert st['specialization']['jaw']==su['specialization']['jaw']==sha(A23)
    assert st['parent']==su['parent'] and st['action_units']==su['action_units']
    assert all(torch.equal(v,su['decoder'][k])for k,v in st['decoder'].items()if not k.startswith('policy_head.'))
    return dict(retain=sha(RETAIN),parents=lock['parents'],parent=st['parent'],station=len(actual),
        shared_non_head=sum(not k.startswith('policy_head.')for k in st['decoder']))

def demo(sp):
    if sp=='test': assert (D/'selection.json').exists()
    a=old.demo(sp,first=True)
    if sp!='test': assert a['desc']==read(PRIOR/'index.json')['data'][sp]
    return a
def log(*a):print(*a,flush=True)
if __name__=='__main__':
    seed(cuda=False);ref=audit()
    ref['splits']={}
    for sp in ['train','val']:
        b=demo(sp);ref['splits'][sp]=b['desc']
        log(sp,b['desc']['valid'],b['desc']['masked'],b['q'].shape,b['episodes'][0]['edges'])
    ref['split']=sha(C/'metadata.json')
    ref['index']=sha(INC/'windows.npz')
    save('index.json',ref)
    log('PASS',ref['shared_non_head'])
