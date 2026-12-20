"""Recompute the frozen branches on the pinned offline split. No interactive device calls."""
from lab import *
from motion_core import Experts,cgraph
from recode import Tokens
from jaw_replay import go,arr,blank,apply,advance
def to(x):return torch.as_tensor(x,device='cuda')
class FrozenJaw(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=torch.jit.load(str(A23),map_location='cuda').eval()
        self.r=torch.jit.load(str(RETAIN),map_location='cuda').eval()
    def forward(self,x,f,t,m):
        _,route,z=self.a(x,f,t,m)
        return self.r(x,f,t,m,route,z)

@torch.inference_mode()
def decide(jaw,x,f,t,ep):
    k=np.unique(ep)
    assert np.array_equal(k,np.arange(len(k)))
    n=[np.flatnonzero(ep==i)for i in k]
    tab=to(np.stack([np.pad(j,(0,max(map(len,n))-len(j)),mode='edge')for j in n]))
    row=to(torch.cat([x,f,t[:,None]],1))
    hist=blank(len(n));tmp=row[tab[:,0]]
    with torch.jit.optimized_execution(False):
        g,d=cgraph(lambda:jaw(tmp[:,:4158],tmp[:,4158:-1],tmp[:,-1],hist))
        outputs=[]
        for j in tab.T:
            tmp.copy_(row[j]);g.replay()
            outputs.append(torch.cat([hist,d[0][:,:1],d[1][:,None].float(),d[2]],1))
            hist.copy_(d[0])
    v=torch.stack(outputs,1).cpu()
    flat=torch.cat([y[:len(i)]for y,i in zip(v,n)])
    return dict(before=flat[:,:52],code=flat[:,52].long(),route=flat[:,53].long(),raw=flat[:,54:])
def cache_file(sp):return 'frozen_'+sp
def frozen(sp):
    if sp=='test':assert (D/'selection.json').exists()
    p=D/(cache_file(sp)+'.pt')
    assert sha(p)==read(p.with_suffix('.json'))['private']
    return load(p)
@torch.no_grad()
def compute(sp,arm,jaw):
    b=demo(sp)
    ref=read(C/'metadata.json')
    eps=[r for r in ref['episodes']if r['split']==sp]
    tok=Tokens(b)
    x=b['x'][0].contiguous()
    f=b['stage'][0].contiguous()
    t=b['t'];q=b['q']
    ep=np.concatenate([np.full(len(e['ix']),i,dtype=np.int64)for i,e in enumerate(b['episodes'])])
    assert np.array_equal(np.concatenate([e['ix']for e in b['episodes']]),np.arange(len(x)))
    edges=np.stack([e['edges'][:5]for e in b['episodes']])
    assert len(edges)==SPLITS[sp]
    st,su=[],[];peak=0.
    log(sp,'branches',len(x))
    for u in range(0,len(x),256):
        ids=np.arange(u,min(len(x),u+256))
        a,c,z=arm.pair(tok[ids],q[ids])
        peak=max(peak,float(abs(z-x[ids,1542:2054]).max()))
        st.append(a);su.append(c)
        if u%4096==0:log('row',u)
    log('latent max',peak)
    z=decide(jaw,x,f,t,ep)
    y=torch.stack([torch.tensor([5.,30.,55.])[z['code']]])[0]
    assert set(y.tolist()).issubset({5.,30.,55.})
    j=b['j']
    wrist=np.load(C/'images.npy',mmap_mode='r')[j,1]
    stamp=np.load(C/'stamps_ns.npy')[j]
    assert (np.diff(j)>0).all()
    for k,e in enumerate(eps):
        inds=np.flatnonzero(ep==k)
        assert j[inds[0]]>=e['start'] and j[inds[-1]]<e['stop']
    feat=dict(x=x,f=f,t=t,ep=torch.from_numpy(ep),j=torch.from_numpy(j),wrist=torch.from_numpy(wrist),
       stamp=torch.from_numpy(stamp),edges=torch.from_numpy(edges),valid=torch.as_tensor(b['valid']),
       steady=torch.from_numpy(np.vstack(st)),sustain=torch.from_numpy(np.vstack(su)),**z)
    sums=[]
    for i,e in enumerate(edges):
        first=np.flatnonzero((ep==i)&(arr(y)==5)&(j<e[1]))
        sums.append(int(j[first[0]]-e[0]) if len(first)else None)
    wh=pack(cache_file(sp)+'.pt',feat)
    meta=dict(private=wh,episodes=len(eps),split=sp,windows=len(x),valid=int(b['valid'].sum()),
              codes=digest(z['code']),latent_max=peak,first_delta=sums,parents=audit()['parents'])
    save(cache_file(sp)+'.json',meta)
    log(sp,'OK',len(eps),sum(v is not None for v in sums),peak,torch.cuda.max_memory_reserved()/2**20)
if __name__=='__main__':
    seed(921)
    audit();log('start',torch.cuda.get_device_name())
    arm=Experts()
    jaw=FrozenJaw()
    for s in sys.argv[1:]:
        compute(s,arm,jaw)
    log('PASS')
