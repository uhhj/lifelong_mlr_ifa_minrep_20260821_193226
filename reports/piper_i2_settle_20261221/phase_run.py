"""Causal offline evaluation of Steady -> learned contact transition -> Sustain."""
from bridge import *
from parent import FrozenJaw,cgraph,to,blank,arr,frozen
from bridge_data import examples
WIDTH=np.array([5.,30.,55.])
def module():
    meta=read(D/'motion_pick.json')
    path=D/(meta['name']+'_best.pt')
    assert sha(path)==meta['sha']
    ck=load(path)
    assert ck['step']==meta['step'] and ck['parents']==read(D/'lock.json')['base']
    return network(ck)
class Triplet(nn.Module):
    def __init__(self):
        super().__init__()
        self.m=module().cuda()
        assert sha(D/'conditioned.pt')==read(D/'context_fit.json')['traced']
        self.a=torch.jit.load(str(D/'conditioned.pt'),map_location='cuda').eval()
        self.r=torch.jit.load(str(RETAIN),map_location='cuda').eval()
    def forward(self,x,f,t,mem,flags,geo):
        z,v,_=self.m(geo,semantics(x),context(mem,t,flags[:,1]))
        p=z.softmax(1)
        w=p[:,EMPTY].square()*flags[:,0]
        route,raw=self.a(x,f,t,mem,w)
        st,mode,out=self.r(x,f,t,mem,route,raw)
        # The same first handle-close handover as the original policy.
        flags2=torch.maximum(flags,torch.stack([(st[:,0]==0).float(),(st[:,0]==1).float()],1))
        return st,mode,out,flags2,p,v,w
def joint(active,p,v,x,st,su):
    q=x[:,-7:-1].astype(float)
    trig=np.flatnonzero(active)
    out=st.copy()
    if len(trig):
        sel=q[trig]
        out[trig]=decision(p[trig],v[trig],sel,su[trig],solve(jac(sel)))
    return out
@torch.inference_mode()
def chrono(model,b,geo,initial=None):
    ep=arr(b['ep']);k=np.unique(ep)
    assert np.array_equal(k,np.arange(len(k)))
    n=[np.flatnonzero(ep==i)for i in k]
    tab=to(np.stack([np.pad(j,(0,max(map(len,n))-len(j)),mode='edge')for j in n]))
    row=to(torch.cat([b['x'],b['f'],b['t'][:,None],as_tensor(geo)],1))
    extra=getattr(model,'extra',0);hist=blank(len(n));flags=torch.zeros(len(n),2+extra,device='cuda');tmp=row[tab[:,0]]
    if initial is not None:
        hist.copy_(initial[0]);flags[:,:2].copy_(initial[1])
    with torch.jit.optimized_execution(False):
        g,d=cgraph(lambda:model(tmp[:,:4158],tmp[:,4158:4307],tmp[:,4307],hist,flags,tmp[:,4308:]))
        out=[]
        for j in tab.T:
            tmp.copy_(row[j]);g.replay()
            s,r,l,new,p,v,w=d
            out.append(torch.cat([hist,flags[:,:2],s[:,:1],r[:,None].float(),l,new[:,:2],p,v.flatten(1),w[:,None],flags[:,2:]],1))
            hist.copy_(s);flags.copy_(new)
    z=torch.stack(out,1).cpu()
    v=torch.cat([y[:len(i)]for y,i in zip(z,n)])
    assert torch.isfinite(v).all() and v.shape[1]==97+extra,v.shape
    return dict(before=v[:,:52],flags=torch.cat([v[:,52:54],v[:,97:]],1),code=v[:,54].long(),route=v[:,55].long(),raw=v[:,56:59],
        active=v[:,59].bool(),prob=v[:,61:66],delta=v[:,66:96].view(-1,5,6),weight=v[:,96])
def moves(b,z=None):
    su=arr(b['sustain']);st=arr(b['steady'])
    if z is None:
        act=np.zeros(len(su),bool)
        for e in torch.unique(b['ep']):
            idx=b['ep']==e
            act[arr(idx)]=np.maximum.accumulate(arr(b['code'][idx])==0)
        return np.where(act[:,None],su,st)
    return joint(arr(z['active']),arr(z['prob']),arr(z['delta']),arr(b['x']),st,su)
def switches(code,ep):
    v=arr(code[ep]);idx=np.flatnonzero(np.diff(v))+1
    return np.stack([idx,WIDTH[v[idx]].astype(int)],1).tolist()
def demo_scores(sp,model):
    b=frozen(sp);a=examples(sp)
    z=chrono(model,b,a['geo_all'])
    nc=arr(z['code']);oc=arr(b['code'])
    raw=moves(b);new=moves(b,z)
    q=arr(b['x'][:,-7:-1]).astype(float)
    g=arr(a['valid']);h=arr(a['natural_class'])
    orig=pos(raw)-pos(q);prop=pos(new)-pos(q)
    prior=~arr(a['active'])
    adv=arr(z['active'])
    rows=[]
    for i in range(SPLITS[sp]):
        mask=b['ep']==i
        oldsw=switches(b['code'],mask);newsw=switches(z['code'],mask)
        rows.append(dict(orig=oldsw,triplet=newsw))
    score=dict(n=len(q),changes=int((nc!=oc).sum()),peak_retry=float(z['weight'].max()),early_samples=int(sum(prior)),
        phase_diff=int((arr(z['route'])!=arr(b['route'])).sum()),approach_equal=np.array_equal(raw[prior],new[prior]),
        unchanged=sum(i['orig']==i['triplet']for i in rows),phases={},edges=rows)
    for k,t in enumerate(CATEGORIES[:3]):
        j=g&(h==k)
        d=np.linalg.norm(orig[j]-prop[j],axis=1)
        score['phases'][t]=dict(n=int(j.sum()),orig=orig[j].mean(0),new=prop[j].mean(0),
            abs_change=np.percentile(d,[50,90,99,100]),over1mm=int(sum(d>1)),
            mean_sustain=float(z['prob'][j,ORIGINAL].mean()),wrong_retry=int((z['weight'][j]>.5).sum()))
    assert score['approach_equal']
    return score,z
if __name__=='__main__':
    seed(1103);audit()
    model=Triplet().eval()
    for sp in sys.argv[1:]:
        s,z=demo_scores(sp,model)
        log(sp,{k:v for k,v in s.items()if k!='edges'})
        save('chrono_'+sp+'.json',s)
    log('PASS',torch.cuda.max_memory_reserved()//2**20)
