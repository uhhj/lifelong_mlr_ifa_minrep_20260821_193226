"""Read-only E15 representation and a separate binary output."""
import sys, json, hashlib
from pathlib import Path
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
INC=HERE.parent/'incremental_i2_original_20261217'
PRE=HERE.parent/'mlr_ifa_b1_i1_drawer_20261214'
CACHE=HERE.parents[2]/'offline_diagnostics/i2_ode_wrist_20261216/cache'
CP=INC/'epoch015.pt'
PIN='e5e12353f5955ed934313591a03f01e77bf7deb15448c155fc868d3c8c5dfd75'
MODES=['full','no_width']
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def write(name,obj):(HERE/name).write_text(json.dumps(obj,allow_nan=False,indent=1)+'\n')
def load(f):return torch.load(f,weights_only=True,map_location='cpu',mmap=True)
def setup():
    torch.set_num_threads(2)
    torch.manual_seed(1715)
    torch.cuda.set_per_process_memory_fraction(.52)
    assert sha(CP)==PIN
def original():
    sys.path.insert(0,str(INC))
    import encode
    encode.seed(42)
    net=encode.model()
    ck=load(CP)
    assert ck['epoch']==15 and ck['task']=='I2' and ck['updates']==6855
    assert ck['parent']==encode.PARENT and ck['prompt']==encode.PROMPT
    for key in ['temporal_transformer','policy_head']:
        getattr(net,key).load_state_dict({k.split('.',1)[1]:v for k,v in ck['decoder'].items()if k.startswith(key+'.')},strict=True)
    net.requires_grad_(False).eval()
    assert not any(p.requires_grad for p in net.parameters())
    return net

@torch.no_grad()
def features(net,base,rows,blind):
    # B x 8 x 4 x 512 frozen text, external, wrist and state tokens.
    assert base.shape[1:]==(8,4,512)
    q=rows.clone().float()
    if blind:
        q[:,:,6]=0.
    q[:,:,6]*=.001
    x=base.float().clone()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        # Rebuild the entire history of state tokens for both conditions.
        lang=x[0,0,0].unsqueeze(0)
        st=net.state_encoder(q.flatten(0,1))
        st=st*(1+net.state_scale(lang))+net.state_shift(lang)
        x[:,:,3]=st.reshape(len(x),8,512)
        z=net.temporal_transformer(x.flatten(1,2))[:,-4].float()
    vis=x[:,:,1:3].flatten(2)
    return torch.cat([z,vis[:,-1],vis[:,-1]-vis[:,:3].mean(1),q.flatten(1)],1)

class Head(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.layers=nn.Sequential(nn.Dropout(.15),nn.Linear(d,192),nn.LayerNorm(192),nn.GELU(),
            nn.Dropout(.25),nn.Linear(192,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x):return self.layers(x).flatten()

def targets(sp):
    ep=[e for e in read(CACHE/'metadata.json')['episodes']if e['split']==sp]
    z=np.load(INC/'windows.npz')
    idx=z['I2_'+sp]
    spec=read(INC/'index.json')['splits']['I2'][sp]
    assert len(ep)==spec['episodes'] and len(idx)==spec['windows']
    assert hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest()==spec['windows_sha']
    v=np.load(CACHE/'gripper_valid.npy').astype(bool)
    u=np.load(CACHE/'command.npy')[:,6]
    j=idx[:,-1]
    q=np.vstack((np.load(CACHE/'state.npy'),z['I2_extra']))
    assert len(np.unique(j))==len(j) and sum(~v[j])==spec['masked']
    target=np.full(len(j),-1)
    near=np.zeros(len(j),bool)
    events=[]
    for e in ep:
        a,b=e['start'],e['stop']
        ids=np.flatnonzero(v[a:b])+a
        edges=ids[1:][np.diff(u[ids]>=50)]
        assert len(edges)>=5 and (u[edges[:5]]>=50).tolist()==[False,True,False,True,False]
        k=np.where((j>=a)&(j<b))[0]
        old=edges.copy()
        # Locate the final rising ramp into the open command. Backtrack
        # at most 12 rows to the last point within 5 mm of the local low.
        for pos in [1,3]:
            r=edges[pos]
            w=ids[(ids>=max(edges[pos-1]+1,r-12))&(ids<=r)]
            if len(w)>=2:
                low=u[w].min()
                prior=w[(u[w]<=low+5)&(w<r)]
                if len(prior):edges[pos]=w[w>prior[-1]][0]
            near[k] |= abs(j[k]-edges[pos])<=12
        assert np.all(np.diff(edges)>0)
        target[k]=(np.searchsorted(edges,j[k],side='right')%2==0)
        events.append((k,edges,old))
    assert target.min()==0 and np.isfinite(q[idx]).all()
    return idx,q,target.astype('f'),near,v[j],events

def head_from(path,device='cuda'):
    ck=load(path)
    assert ck['base']==PIN
    head=Head(len(ck['center']))
    head.load_state_dict(ck['weights'],strict=True)
    return head.to(device).eval(),ck['center'].to(device),ck['scale'].to(device)
