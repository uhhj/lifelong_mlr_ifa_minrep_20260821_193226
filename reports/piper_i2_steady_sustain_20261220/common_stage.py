"""Isolated offline I2 experiment. No hardware, workers, deployment changes or field fitting."""
from pathlib import Path
import os,sys,json,hashlib,time,copy,math,random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent
O=D.parent
WD=O.parent
S=WD/'piper_test_console_pika_b1_full_v1'
INC=O/'incremental_i2_original_20261217'
REF=O/'i2_e15_approach_20261220'
BAL=O/'i2_balance_20261220'
J=O/'i2_e15_ready_20261218'
RAW=O/'i2_e15_A123_20261218'
SIDE=O/'i2_e15_A4_20261218'
STEADY=REF/'steady_offline.pt'
SUSTAIN=BAL/'sustain_offline.pt'
A23=J/'step_A23.pt'
SPLITS={'train':50,'val':8,'test':8}
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb')as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def load(p):return torch.load(p,weights_only=True,map_location='cpu',mmap=True)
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
def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def seed(n=427,cuda=True):
    torch.set_num_threads(3)
    if cuda:
        torch.cuda.set_per_process_memory_fraction(.39)
        torch.backends.cuda.matmul.allow_tf32=False
    random.seed(n);np.random.seed(n);torch.manual_seed(n)
def audit():
    lock=read(D/'lock.json')
    actual={str(p.relative_to(S)):sha(p)for p in S.rglob('*')if p.is_file()and p.suffix in ('.py','.json') and '__pycache__'not in p.parts}
    assert actual==lock['station'] and len(actual)==199
    assert lock['parents']=={p.name:sha(p)for p in (STEADY,SUSTAIN,A23)}
    assert lock['parents']==dict(zip([STEADY.name,SUSTAIN.name,A23.name],[
      'cbc2749b82e3cb675c1e9d18e8bcbfc398f279899a337d19e4ef0c52c421b2f4',
      '5952c7579e2cbf429d1a7272a87e77e383500ca455b74975177a5a66fdc47f74',
      '051e009a5d1ebaa1b63da4834f5dd6980141841947b421dff111ea08083d8436']))
    js=read(J/'push_selection.json')
    assert js['name']=='A23' and js['epoch']==13 and sha(J/'A23.pt')==js['head']
    st,su=map(load,[STEADY,SUSTAIN])
    assert st['specialization']['updates']==1440 and su['specialization']['updates']==1560
    assert st['specialization']['jaw']==su['specialization']['jaw']==sha(A23)
    assert st['parent']==su['parent'] and st['action_units']==su['action_units']
    assert all(torch.equal(v,su['decoder'][k])for k,v in st['decoder'].items()if not k.startswith('policy_head.'))
    return dict(parents=lock['parents'],parent=st['parent'],station=len(actual),
        shared_non_head=sum(not k.startswith('policy_head.')for k in st['decoder']))
sys.path.insert(0,str(S))
from i1_eef_ik import fk
def pos(x):
    return fk(np.asarray(x,dtype=float).reshape(-1,6))[0].reshape(*x.shape[:-1],3)
def demo(sp,first=False):
    assert sp in SPLITS
    if sp=='test':assert (D/'selected.json').exists()
    sys.path.insert(0,str(RAW))
    import prepare as src
    assert sha(RAW/'prepare.py')=='1c518ac7e64b7c6a6f787ee6738279e4d73037044eb4ad1b8014a0a8c4960c4e'
    m=read(J/'preflight.json')
    assert sha(src.CACHE/'metadata.json')==m['split_hash'] and sha(INC/'windows.npz')==m['index_hash']
    episodes=read(src.CACHE/'metadata.json')['episodes']
    assert len(set(e['episode_id']for e in episodes))==len(episodes)==66
    assert [sum(e['split']==k for e in episodes)for k in SPLITS]==list(SPLITS.values())
    d,t,aux,desc=src.info(sp)
    assert desc['episodes']==SPLITS[sp]
    ref=lambda p:read(p/'test_cache.json') if sp=='test' else read(p/'prepared.json')[sp]
    rh,sh=ref(RAW),ref(SIDE)
    assert all(rh[k]==v and sh[k]==v for k,v in desc.items())
    assert sha(RAW/(sp+'.pt'))==rh['private_hash']==sh['reference_cache']
    assert sha(SIDE/(sp+'.pt'))==sh['side_hash']
    b=load(RAW/(sp+'.pt'));side=load(SIDE/(sp+'.pt'))
    assert np.array_equal(b['times'].numpy(),t) and np.array_equal(b['valid'].numpy(),d['ok'])
    assert np.array_equal(b['target'].numpy(),d['goal'])and np.array_equal(b['aux'].numpy(),aux)
    assert digest(side['pixels'])==sh['wrist_sha']
    sl=slice(0,1 if first else 2)
    stage=b['stage'][sl]
    x=torch.cat([side['pixels'][None].expand(len(stage),-1,-1),stage[:,:,:6],b['x'][sl]],-1)
    assert x.shape[2]==4158 and torch.isfinite(x).all()
    q=x[0,:,-56:].reshape(-1,8,7).numpy()
    assert np.allclose(q[:,:,:6],d['q'][d['idx'],:6],atol=1e-6)
    assert np.allclose(q[:,:,6]*1000,d['q'][d['idx'],6],atol=.0001)
    episodes=[dict(ix=np.array(k),edges=np.asarray(e),row=d['j'][k])for k,e,_ in d['es']]
    return dict(x=x,stage=stage,t=b['times'],valid=d['ok'],y=d['goal'],aux=aux,q=q,
              episodes=episodes,desc=desc,idx=d['idx'],j=d['j'],sp=sp,cache=src.CACHE)
def explore(sp):
    b=demo(sp);q=b['q'];p=pos(q[:,-1,:6])
    ix=[];g=[];m=0
    for ep in b['episodes']:
        k,e,r=ep.values()
        j=k[np.searchsorted(r,e[0])]
        ix.append(j);g.append(q[j,-1,6]*1e3)
        m+=int(b['valid'][j])
    print(sp,b['desc'],'events',m,'gap',np.round(np.percentile(g,[0,50,100]),1),'pose',np.round(np.percentile(p[ix],[0,50,100],axis=0),1),flush=True)
    return b['desc']
if __name__=='__main__':
    seed(cuda=False)
    a=audit();print(a,flush=True)
    a['data']={sp:explore(sp)for sp in ('train','val')}
    save('index.json',a)
    print('PASS')
