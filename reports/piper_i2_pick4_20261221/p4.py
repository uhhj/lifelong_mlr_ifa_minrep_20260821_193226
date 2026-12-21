"""Private I2 training workspace. Immutable three-stage prefix and independent data splits."""
from pathlib import Path
import os,sys,time,json,math,hashlib,copy,random
from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import cv2
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
O=D.parent; W=O.parent
B=O/'i2_settle_20261221'
M=O/'i2_settle_console_20261221'
I=O/'incremental_i2_original_20261217'
C=W.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
S=W/'piper_test_console_pika_b1_full_v1'
R=W/'policy_runs'
ID='I2-MLR-IFA-E15-Steady1440-SettleHeld-Sustain1560-Retain15-20261221'
def log(*a):print(*a,flush=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(2**22),b''):h.update(b)
    return h.hexdigest()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def js(v):
    if isinstance(v,(np.floating,np.integer,np.bool_)):return v.item()
    if isinstance(v,(np.ndarray,torch.Tensor)):return v.tolist()
    raise TypeError(str(type(v)))
def save(name,v):
    p=D/(name+'.json')
    assert p.parent==D
    q=p.with_suffix('.inprogress')
    q.write_text(json.dumps(v,ensure_ascii=False,indent=1,default=js,allow_nan=False)+'\n')
    q.replace(p)
def readj(name):return read(D/(name+'.json'))
def load(p):return torch.load(p,weights_only=True,map_location='cpu',mmap=True)
def pack(name,v):
    p=D/(name+'.pt');q=p.with_suffix('.staging')
    assert p.parent==D
    torch.save(v,q)
    q.replace(p)
    return sha(p)
def seed(s,cuda=True):
    torch.set_num_threads(3);cv2.setNumThreads(1)
    if cuda:
        torch.cuda.set_per_process_memory_fraction(.49)
        torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(s);np.random.seed(s);random.seed(s)
def array(t):return t.detach().cpu().numpy() if isinstance(t,torch.Tensor)else np.asarray(t)
def tensor(v):return torch.as_tensor(v,device='cuda')
def pct(x):return np.percentile(x,[10,50,90],axis=0).round(4)
def phase_episodes(ep):
    for i in np.unique(ep):yield np.flatnonzero(ep==i)
sys.path.insert(0,str(S))
from i1_eef_ik import fk
profile=read(S/'profiles.json')[ID]
def scan():
    return {str(p.relative_to(S)):sha(p)for p in S.rglob('*') if p.is_file()and p.suffix in ('.py','.json')and '__pycache__'not in p.parts}
def audit():
    assert __debug__ and D.parent.name=='offline_training'
    state=scan()
    assert state=={**read(M/'before.json'),**read(M/'installed.json')['changed']} and len(state)==203
    ref=read(B/'candidate.json')
    assert sha(B/'candidate.json')=='61a67921883d4b517717e693f49237af7984be95699af9b64a7677b2fd54eaf7'
    assert ref['settings']==dict(close=5,cube=30,open=55,duration=30,transport='pika_usb17')
    assert profile['family']=='MLR+IFA' and profile['task']=='I2' and profile['epoch']==15
    assert profile['arm_adapter']=='steady_settle_held_sustain'
    assert [profile['gripper_close_mm'],profile['field_m6']['cube_mm'],profile['gripper_open_mm'],profile['duration'],profile['gripper_transport']]==[5,30,55,30,'pika_usb17']
    files=[(W/profile['checkpoint'],profile['sha256'])]+[(W/profile[k]['path'],profile[k]['sha256'])for k in ['approach','jaw_step','retain_step','settle_transition','settle_held']]
    assert {f.name:v for f,v in files}==ref['artifacts']
    for f,v in files:assert sha(f)==v,f.name
    assert sha(W/profile['incremental_i2']['base'])==profile['incremental_i2']['parent']
    assert sha(C/'metadata.json')==read(B/'index.json')['split']
    assert sha(I/'windows.npz')==read(B/'index.json')['index']
    return dict(encoder=profile['incremental_i2']['parent'],frozen=ref['artifacts'],station=len(state),
        station_digest=hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest(),
        split=sha(C/'metadata.json'),windows=sha(I/'windows.npz'),settings=ref['settings'])
def items(sp):return [e for e in read(C/'metadata.json')['episodes']if e['split']==sp]
def frozen(sp,check=False):
    if sp=='test':assert (D/'selected.json').is_file()
    p=B/('frozen_'+sp+'.pt')
    if check:assert sha(p)==read(p.with_suffix('.json'))['private']
    return load(p)
def banks():
    return {k:np.load(C/(k+'.npy'),mmap_mode='r')for k in ('state','command','gripper_valid','gap_after','stamps_ns','images')}
def changes(u):return np.flatnonzero(u[:-1]!=u[1:])+1
def crossings(a,e):
    good=np.flatnonzero(a['gripper_valid'][e['start']:e['stop']])+e['start']
    return good[changes(a['command'][good,6]>=50)]
def edges(a,e):
    # The legacy five marks end with the start of the final drawer push.
    # A later grip adjustment in test episode 7 lies wholly beyond the evaluated phase.
    raw=crossings(a,e)
    if len(raw)>5:
        assert e['split']=='test' and np.all(raw[5:]>raw[4])
    return raw[:5]
def validate_split(sp,b):
    a=banks();z=np.load(I/'windows.npz');win=z['I2_'+sp]
    j=array(b['j']);valid=array(b['valid']);ep=array(b['ep'])
    q=np.vstack([a['state'],z['I2_extra']]);n=len(a['state'])
    assert np.array_equal(win[:,-1],j)and (np.diff(j)>0).all()
    h=array(b['x'])[:,-56:].reshape(-1,8,7)
    assert np.max(abs(h[:,:,:6]-q[win,:6]))<.00001
    assert np.max(abs(h[:,:,6]*1000-q[win,6]))<.0002
    assert np.isfinite(h).all()and np.array_equal(b['stamp'],a['stamps_ns'][j])
    rows=items(sp);ranks=[];gaps=0
    for i,e in enumerate(rows):
        v=np.where(ep==i)[0];data=win[v];take=data[data<n]
        assert take.min()>=e['start']and take.max()<e['stop']
        assert len(edges(a,e))==5 and np.array_equal(edges(a,e)[::2],array(b['edges'][i])[::2])
        assert np.array_equal(b['wrist'][v[0]],a['images'][j[v[0]],1])
        ranks.append(e['reverse_rank']);gaps+=int(a['gap_after'][e['start']:e['stop']].sum())
    assert len(rows)==len(np.unique(ep))
    if sp in ('train','val'):
        ref=read(B/'index.json')['splits'][sp]
        assert int(valid.sum())==ref['valid']and len(j)==ref['windows']
    return dict(split=sp,episodes=len(rows),frames=sum(e['stop']-e['start']for e in rows),windows=len(j),
      valid=int(valid.sum()),masked=int((~valid).sum()),gaps=gaps,index_hash=digest(win),source=read(B/('frozen_'+sp+'.json'))['private'],
      prefix=int((win[:,0]>=n).sum()),rank_digest=digest(ranks),post_push_crossings=[len(crossings(a,e))-5 for e in rows])
def main():
    seed(42);u=audit()
    rows=read(C/'metadata.json')['episodes']
    assert len({e['episode_id']for e in rows})==len(rows)==66
    assert Counter(e['split']for e in rows)==dict(train=50,val=8,test=8)
    sets=[set(np.load(I/'windows.npz')['I2_'+sp][:,-1])for sp in ('train','val','test')]
    assert sum(map(len,sets))==len(set.union(*sets))
    u['splits']={}
    for sp in ('train','val'):
        b=frozen(sp,True);rec=validate_split(sp,b);u['splits'][sp]=rec
        log('verified',rec)
    save('audit',u)
    log('PASS',u['settings'])
if __name__=='__main__':main()
