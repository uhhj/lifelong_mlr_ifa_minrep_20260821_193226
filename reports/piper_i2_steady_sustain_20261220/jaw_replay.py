"""Chronological A23 replay. Every alternative feeds back its own predicted history."""
from common_stage import *
def blank(n):
    s=torch.zeros((n,52),device='cuda')
    s[:,0]=2.
    return s
def advance(s,new,now,w):
    changed=new!=s[:,0]
    out=torch.stack([new,torch.where(changed,1.,s[:,1]),torch.where(changed,now,s[:,2]),torch.where(changed,w,s[:,3])],1)
    return torch.cat([out,s[:,5:],(new!=2).float()[:,None]],1)
def apply(label,prev,stage):
    obj=((stage>=3)&(stage<=5)).float()
    return torch.where(label==2,2.,torch.where((label==0)&(prev==2),obj,prev))
def go(a):return torch.as_tensor(a,device='cuda')
def arr(t):return t.detach().cpu().numpy()
class Replay:
    def __init__(self):
        self.teacher=torch.jit.load(str(A23),map_location='cuda').eval()
        self.graphs={}
    @torch.no_grad()
    def decide(self,row,state):
        t=row[:,-3];inc=row[:,-2];overwrite=row[:,-1]
        _,route,logits=self.teacher(row[:,:4158],row[:,4158:4307],t,state)
        pred=torch.stack([logits[:,0]+inc,logits[:,1],logits[:,2]],1)
        cmd=apply(pred.argmax(1),state[:,0],route)
        # This input is always -1 in ordinary replay. The existing six-step
        # lag benchmark alone uses this port to inject prior intentions.
        current=torch.where(overwrite>=0,overwrite,cmd)
        return advance(state,current,t,row[:,4157]*1.e3),route,logits
    @torch.no_grad()
    def walk(self,x,stage,t,inc=None,initial=None,force=None):
        if inc is None:inc=torch.zeros_like(t)
        if force is None:force=-torch.ones_like(t)
        assert x.shape[:2]==stage.shape[:2]==t.shape==inc.shape==force.shape
        data=torch.cat((x,stage,t[...,None],inc[...,None],force[...,None]),2).transpose(0,1).contiguous()
        b=x.shape[0]
        if b not in self.graphs:
            r=data[0].clone()
            s=blank(b)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.jit.optimized_execution(False):
                with torch.cuda.stream(stream):
                    for _ in range(4):self.decide(r,s)
                torch.cuda.current_stream().wait_stream(stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    after,route,raw=self.decide(r,s)
            self.graphs[b]=r,s,graph,after,route,raw
        r,s,graph,after,route,raw=self.graphs[b]
        s.copy_(initial if initial is not None else blank(b))
        hist=torch.empty((len(data)+1,b,52),device='cuda')
        stages=torch.empty((len(data),b),dtype=torch.long,device='cuda')
        prob=torch.empty((len(data),b,3),device='cuda')
        hist[0].copy_(s)
        for j,y in enumerate(data.unbind()):
            r.copy_(y);graph.replay();s.copy_(after)
            hist[j+1].copy_(after);stages[j].copy_(route);prob[j].copy_(raw)
        return hist.transpose(0,1).contiguous(),stages.T.contiguous(),prob.transpose(0,1).contiguous()
class Demonstrations:
    def __init__(self,b):
        sys.path.insert(0,str(RAW))
        import rollout
        assert sha(RAW/'rollout.py')=='c065bf86dc32aa54f3a998455eabcc49ddf4ad305824510286d58433ae0c58a3'
        self.d=d=rollout.details(b['sp'])
        self.ev=rollout.score
        ix,self.lens,_,self.cases=rollout.gather_plan(d)
        self.ix=go(ix)
        self.b=b
        self.x,self.f,self.t=map(go,[b['x'],b['stage'],b['t']])
        self.c=go(np.stack([np.pad(u['idx'],(0,18-len(u['idx'])),mode='edge')for u in self.cases]))
        self.ep=go([u['b']for u in self.cases]);self.first=go([u['first']for u in self.cases])
        self.prior=go([u['prior']for u in self.cases])
        self.force=go(np.stack([np.where(np.pad(u['dt'],(0,18-len(u['idx'])),constant_values=18)<u['lag'],u['prior'],-1) for u in self.cases])).float()
    @torch.no_grad()
    def run(self,replay,delta=None,with_logits=False):
        ix=self.ix
        if delta is None:delta=torch.zeros_like(self.x[:,:,0])
        s,stage,raw=replay.walk(self.x[0,ix],self.f[0,ix],self.t[ix],delta[0,ix])
        def flat(a):
            f=arr(a)
            return np.concatenate([v[:n]for v,n in zip(f,self.lens)])
        goal=flat(s[:,1:,0]).astype(int)
        prev=s[self.ep,self.first-1]
        j=ix[self.ep,self.first-1]
        prime=advance(prev,self.prior.float(),self.t[j],self.x[0,j,-1]*1000.)
        c=self.c
        u,_,_=replay.walk(self.x[1,c],self.f[1,c],self.t[c],delta[1,c],prime,self.force)
        metrics=self.ev(goal,self.d,arr(u[:,1:,0]).astype(int),self.cases,True)
        first=[]
        for ep in self.b['episodes']:
            k,e,r=ep.values()
            z=np.flatnonzero((goal[k]==0)&self.b['valid'][k]&(r<e[1]))
            first.append(int(r[z[0]]-e[0])if len(z)else None)
        v=metrics['counts']
        v.update(first=first,early=sum(a is not None and a<0 for a in first),
                early_all=int(((goal!=2)&(self.b['aux']==0)&self.b['valid']).sum()),
                first12=sum(a is not None and 0<=a<12 for a in first))
        if with_logits:return v,goal,flat(s[:,:-1]),flat(raw),flat(stage)
        return v
def inspect(sp):
    b=demo(sp);r=Replay()
    v,goal,prior,raw,stage=Demonstrations(b).run(r,with_logits=True)
    print(v,flush=True)
    if sp=='val':
        truth=read(J/'A23.json')['best']['counts']
        assert all(v[k]==a for k,a in truth.items()),[(k,v[k],a)for k,a in truth.items()if v[k]!=a]
    a=b['aux'];ok=b['valid']
    idx=np.concatenate([e['ix'][np.searchsorted(e['row'],e['edges'][0])+np.arange(-12,11)] for e in b['episodes']])
    score=raw[:,0]-raw[:,1:].max(1)
    points=np.percentile(score[idx].reshape(-1,23),[0,50,90,100],axis=0).round(1)
    print('margin',points,flush=True)
    print('mean',b['stage'][0,idx,:6].mean(0),'std',b['stage'][0,idx,:6].std(0))
    return v
if __name__=='__main__':
    seed()
    audit()
    save('a23_reference.json',{k:inspect(k)for k in ['val','train']})
    print('PASS')
