"""Private adapter training on frozen features, only original training rows."""
from pathlib import Path
import os,json,sys,hashlib,copy,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
D=Path(__file__).resolve().parent
M=D.parents[1]
B=M.parent/'offline_diagnostics'
R=D.parent/'mlr_ifa_b1_i1_drawer_20261214'
sys.path.insert(0,str(B/'i1_train50_ode_eef_abcd_20261208/code'))
sys.path.insert(1,str(B/'i1_ode_v3_bc_20261207/code'))
import eef4geo as geo
NAMES={'B1':'b1_d_train50_20261209','I1':'i1_ode_v3_bc_20261207','B3':'b3_drawer_state4_20261209'}
RUNS={1:('B1',31),2:('B1',31),3:('I1',31),4:('I1',31),5:('B3',4),6:('B3',7),7:('B3',100),8:('B3',100),9:('B3',100),10:('B3',100),11:('B3',10),12:('B3',10),13:('B3',10)}
def read(p):return json.loads(p.read_bytes())
def save(p,o):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=1))
    tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def med(x):return float(np.median(x))
def source(task):
    root=B/NAMES[task]/'cache'
    q,a,mask,ts=[np.load(root/(k+'.npy')) for k in ('state','command','gripper_valid','stamps_ns')]
    meta=read(root/'metadata.json')['episodes']
    owner=np.zeros(len(q),int)
    rel=np.zeros((len(q),2),int)
    calls=[]
    if task=='B3': marks=read(B/'b3_drawer_state5_20261213/variants/J/phase_marks.json')
    for j,e in enumerate(meta):
        l,h=e['start'],e['stop']
        owner[l:h]=j
        if task=='B3':
            m=marks[j]
            assert m['start']==l and m['stop']==h
            c,r=m['close'],m['release']
        else:
            runs=np.flatnonzero(np.diff(np.r_[False,a[l:h,6]<50,False])).reshape(-1,2)
            if not len(runs):continue
            c,r=runs[np.argmax(np.diff(runs,axis=1)[:,0])]+l
        rel[l:h]=[c,r]
    return q.astype(float),a.astype(float),mask,owner,rel,ts
class Heads(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(n,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.12),
                                 nn.Linear(256,128),nn.GELU())
        self.joint=nn.Linear(128,6)
        self.tool=nn.Linear(128,6)
        self.jaw=nn.Linear(128,1)
    def forward(self,x):
        z=self.trunk(x)
        return torch.cat([self.joint(z),self.tool(z),self.jaw(z)],dim=1)
def decode(q,raw,out):
    z,R0=geo.fk(q[:,:6])
    x,r=geo.fk(raw[:,:6])
    j,Q=geo.fk(q[:,:6]+out[:,:6])
    p,S=geo.compose(q[:,:6],out[:,6:12])
    return z,dict(raw=(x,r),joint=(j,Q),tool=(p,S)),dict(binary=raw[:,6]<50,classification=out[:,-1]>0)
def metrics(task,ids,data,raw,out):
    q0,a0,mask,own,cr,t=data
    q,a=q0[ids],a0[ids]
    c,r=cr[ids].T
    owner=own[ids]
    valid=mask[ids].astype(bool)
    assert (c<r).all()
    truth=(ids>=c)&(ids<r)
    z,arms,jaws=decode(q,raw,out)
    g,H=geo.fk(a[:,:6])
    arm={};jaw={};holdpair={}
    groups=[np.flatnonzero(owner==e) for e in np.unique(owner)]
    assert len(groups)==8
    def macro(x,ok):
        vals=[float(np.mean(x[ii[ok[ii]]])) for ii in groups if ok[ii].any()]
        assert vals
        return round(float(np.mean(vals)),5)
    for method,(p,R1) in arms.items():
        err=np.linalg.norm(p-g,axis=1)
        diff=p-z
        gt=g-z
        dot=np.sum(diff*gt,axis=1)>0
        arm[method]=dict(full_mm=macro(err,ids>=0),approach_dir=macro(dot,(ids<c)&(np.linalg.norm(gt,axis=1)>1)),
            alignment_mm=macro(err,(ids<=c)&(ids>=c-15)),rotation_deg=macro(geo.rotation_deg(R1,H),ids>=0),
            release_motion_mm=macro(err,(ids>=r-12)&(ids<=r+4)))
        if task=='B3':
            use=truth&(-gt[:,1]>1)&valid
            arm[method]['outward']=macro(-diff[:,1]>1,use)
            for key,closed in jaws.items():
                good=closed&(-diff[:,1]>1)
                starts=np.where((np.diff(ids)==1)&use[:-1]&use[1:])[0]
                starts=starts[own[ids[starts]]==own[ids[starts+1]]]
                good2=good[starts]&good[starts+1]
                holdpair[method+'_'+key]=[int(good2.sum()),len(starts)]
    for method,closed in jaws.items():
        def times(want_open):
            errors=[]
            for jj in groups:
                cc,rr=cr[ids[jj[0]]]
                mid=(cc+rr)//2
                phase=(ids>=mid) if want_open else (ids<mid)
                hit=jj[phase[jj]&valid[jj]&(closed[jj]!=want_open)]
                if len(hit):errors.append(abs(int(t[ids[hit[0]]])-int(t[rr if want_open else cc]))/1e6)
            return [len(errors),round(med(errors),1) if errors else None,round((sum(min(2000,e) for e in errors)+2000*(8-len(errors)))/8,2)]
        jaw[method]=dict(close=times(False),release=times(True),hold=macro(closed,truth&(ids>=c+7)&(ids<r-3)&valid),
          early=macro(closed,(ids<c-12)&valid),accuracy=macro(truth==closed,valid))
    return dict(arm=arm,jaw=jaw,pair=holdpair)
def run(task,epoch):
    tag=task+'_'+str(epoch)
    d=np.load(D/(tag+'.npz'))
    cp=R/f'ep{epoch-1:03d}.pt'
    assert sha(cp)==str(d['sha'])
    idx=d['idx']
    features=d['features'].astype(np.float32)
    raw=d['pred'].astype(float)
    data=source(task)
    q,a,m,owner,cr,t=data
    split=np.split(np.arange(len(idx)),np.cumsum(d['splits'])[:-1])
    train,val,test=split
    pools=[set(owner[idx[ii]]) for ii in split]
    assert list(map(len,pools))==[50,8,8] and len(set.union(*pools))==66
    assert len(set(idx))==len(idx)
    ids=idx[train]
    c,r=cr[ids].T
    assert np.all(c<r)
    label=((ids>=c)&(ids<r)).astype(float)
    rel=geo.relative(q[ids,:6],a[ids,:6])
    gt=geo.fk(a[ids,:6])[0]
    assert np.max(abs(geo.compose(q[ids,:6],rel)[0]-gt))<1e-6
    y=np.column_stack([a[ids,:6]-q[ids,:6],rel])
    scale=np.maximum(1e-5,np.percentile(np.abs(y),97,axis=0))
    weight=1.+2.*(np.minimum(abs(ids-c),abs(ids-r))<=10)
    if task=='B3':
        weight+=label*1.5
    torch.manual_seed(42)
    X=torch.as_tensor(features,device='cuda')
    mu=X[train].mean(0)
    sig=X[train].std(0).clamp_min(.002)
    X=(X-mu)/sig
    net=Heads(X.shape[1]).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.001,fused=True)
    yy=torch.as_tensor(np.column_stack([y/scale,label,m[ids],weight]),dtype=torch.float32,device='cuda')
    values={}
    tr=torch.as_tensor(train,device='cuda')
    for e in range(1,25):
        net.train()
        for u in torch.randperm(len(tr),device='cuda').split(256):
            opt.zero_grad(set_to_none=True)
            z=net(X[tr[u]])
            target=yy[u]
            loss=F.smooth_l1_loss(z[:,:12],target[:,:12],reduction='none',beta=.25).mean(1)
            intent=F.binary_cross_entropy_with_logits(z[:,12],target[:,12],reduction='none')
            loss=((loss*3+intent*target[:,13])*target[:,14]).mean()
            loss.backward()
            opt.step()
        if e in (1,4,8,12,16,20,24):
            assert torch.isfinite(loss)
            net.eval()
            with torch.no_grad():pred=net(X[val]).cpu().numpy()*np.r_[scale,1]
            score=metrics(task,idx[val],data,raw[val],pred)
            values[str(e)]=score
            torch.save(dict(net=net.state_dict(),mean=mu,std=sig,scale=torch.tensor(scale),source=str(d['sha'])),D/f'{tag}_adapter{e}.pt')
    save(D/(tag+'_val.json'),dict(source=str(d['sha']),name=tag,train=len(ids),episodes=list(map(len,pools)),val=values))
    print('trained',tag,len(ids),time.ctime(),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.10)
    for a,b in dict.fromkeys(RUNS.values()) if len(sys.argv)>1 else [('B1',31),('I1',31),('B3',100),('B3',10),('B3',4),('B3',7)]:
        if (D/f'{a}_{b}_val.json').exists():continue
        while not (D/f'{a}_{b}.npz').exists():
            time.sleep(7)
        run(a,b)
