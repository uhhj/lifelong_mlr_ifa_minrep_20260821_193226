"""Fast, strictly causal jaw decoding. GRU states and target histories fork together."""
from memory import *

def make_input(z,w,f,t,route,force):
    return torch.cat([z,w,f,t[...,None],route.float()[...,None],force.float()[...,None]],-1).contiguous()
def unpack(row,dim):
    return (row[:,:dim],row[:,dim:dim+3],row[:,dim+3:-3],row[:,-3],row[:,-2],row[:,-1])

class Runner:
    def __init__(self,m):
        self.m=m
        self.dim=256 if m.name=='A3' else 192
        self.graphs={}
    @torch.no_grad()
    def single(self,row,s):
        z,w,f,t,route,force=unpack(row,self.dim)
        target,c,stage=self.m.step(z,w,f,t,s,route)
        new=torch.where(force==-2,s[:,0],torch.where(force>=0,force,target))
        return advance(s,new,t,w[:,0]),stage
    @torch.no_grad()
    def decode(self,z,w,feat,tm,prior=None,route=None,force=None):
        if route is None:route=-torch.ones_like(tm)
        if force is None:force=-torch.ones_like(tm)
        rows=make_input(z,w,feat,tm,route,force).transpose(0,1).contiguous()
        if prior is None:prior=blank(len(z))
        n=len(z)
        if n not in self.graphs:
            x=rows[0].clone()
            s=prior.clone()
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):self.single(x,s)
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                after,phase=self.single(x,s)
            self.graphs[n]=x,s,graph,after,phase
        x,s,graph,after,phase=self.graphs[n]
        s.copy_(prior)
        hist=torch.empty((len(rows)+1,n,52),device=s.device)
        stages=torch.empty((len(rows),n),device=s.device,dtype=torch.long)
        hist[0].copy_(prior)
        for j,r in enumerate(rows.unbind()):
            x.copy_(r)
            graph.replay()
            s.copy_(after)
            hist[j+1].copy_(after)
            stages[j].copy_(phase)
        return hist.transpose(0,1).contiguous(),stages.T.contiguous()

def encode_seq(m,x,w,previous=None):
    if m.name!='A3' or previous is None:return m.encode(x,w)
    z=m.core.body((x-m.mu)/m.sd)
    h,_=m.gru_forward(torch.cat([z,(w-30)/20],-1),previous[:,192:].unsqueeze(0).contiguous())
    return torch.cat([z,h],-1)

def gather_plan(d):
    lens=[len(k) for k,e,o in d['es']]
    ix=np.stack([np.pad(k,(0,max(lens)-len(k)),mode='edge') for k,e,o in d['es']])
    route=np.zeros(len(d['j']),int)
    # Matched historical measurement only. The actual selection uses predicted stages.
    for k,e,o in d['es']:
        mid=(e[1]+e[2])/2;end=(e[3]+e[4])/2
        route[k]=np.where((d['j'][k]>=mid)&(d['j'][k]<end),4,1)
    cases=[]
    for b,(k,e,o) in enumerate(d['es']):
        for ordinal,edge in enumerate(e):
            good=np.flatnonzero((d['ref'][k]==edge)&(d['dt'][k]<18))
            if not len(good):continue
            for lag in (0,6):
                active=good[(d['dt'][k[good]]>=lag)&d['ok'][k[good]]]
                if not len(active)or d['dt'][k[active[0]]]>=lag+6:continue
                assert (np.diff(good)==1).all() and good[0]>0
                original=k[active[0]]
                cases.append(dict(b=b,first=int(good[0]),idx=k[good],lag=lag,
                    prior=int(d['prior'][original]),goal=int(d['goal'][original]),
                    ordinal=ordinal,valid=d['ok'][k[good]],dt=d['dt'][k[good]]))
    return ix,lens,route,cases

def gpu(x):return torch.as_tensor(x,device='cuda')
def array(x):return x.detach().cpu().numpy()
class DemoEval:
    def __init__(self,batch,d):
        self.d=d
        ix,self.lens,route,self.cases=gather_plan(d)
        self.ix=gpu(ix)
        self.rt=gpu(route)
        self.x,self.f=batch['x'],batch['stage']
        self.t=batch['times']
        self.ix2=gpu(np.stack([np.pad(u['idx'],(0,18-len(u['idx'])),mode='edge') for u in self.cases]))
        self.b=gpu([u['b']for u in self.cases])
        self.j=gpu([u['first']for u in self.cases])
        self.prior=gpu([u['prior']for u in self.cases])
        self.force=gpu(np.stack([np.where(np.pad(u['dt'],(0,18-len(u['idx'])),constant_values=18)<u['lag'],u['prior'],-1) for u in self.cases]))
        self.w=observations(self.x)
    @torch.no_grad()
    def run(self,r,matched=False,record=False):
        m=r.m
        m.eval()
        ix=self.ix
        z=encode_seq(m,self.x[0,ix],self.w[0,ix])
        states,phase=r.decode(z,self.w[0,ix],self.f[0,ix],self.t[ix],
            route=self.rt[ix]if matched else None)
        decision=array(states[:,1:,0]).astype(int)
        flat=np.concatenate([a[:n]for a,n in zip(decision,self.lens)])
        # Independent fault probes. The prefix is never replaced with future observations.
        ix2=self.ix2
        prior=states[self.b,self.j].clone()
        before=states[self.b,self.j-1]
        previous=self.ix[self.b,self.j-1]
        prior=advance(before,self.prior.float(),self.t[previous],self.w[0,previous,0])
        zz=encode_seq(m,self.x[1,ix2],self.w[1,ix2],z[self.b,self.j-1])
        out,_=r.decode(zz,self.w[1,ix2],self.f[1,ix2],self.t[ix2],
            prior,self.rt[ix2]if matched else None,self.force)
        rescue=array(out[:,1:,0]).astype(int)
        return score(flat,self.d,rescue,self.cases,record)

def score(flat,d,rescue,cases,record):
    items=[];segments=[];full=[];changes=[];error=0;hits=0;raw=0;refs=0
    for seq,u in zip(rescue,cases):
        dt=u['dt'];lag=u['lag']
        stream=(dt>=lag)&u['valid']
        observed=seq[:len(dt)]==u['goal']
        match=np.flatnonzero(stream&observed&(dt<lag+6))
        hit=len(match)>0
        held=bool(hit and observed[stream&(dt>=dt[match[0]])].all())
        complete=bool(np.array_equal(dt[stream],np.arange(lag,18)))
        items.append([int(hit),int(held),int(complete),u['ordinal'],lag])
    for ep,(k,e,o) in enumerate(d['es']):
        y=flat[k];j=d['j'][k];ok=d['ok'][k]
        flips=np.flatnonzero(((y==2)!=np.r_[True,y[:-1]==2])&ok)
        taken=set()
        for order,ref in enumerate(e):
            options=[v for v in flips if v not in taken and (y[v]==2)==bool(order%2) and abs(j[v]-ref)<=6]
            if options:taken.add(min(options,key=lambda v:abs(j[v]-ref)))
        hits+=len(taken);refs+=len(e);raw+=len(flips)
        error+=int(((y!=d['goal'][k])&ok).sum())
        pair=[]
        for order in (0,2):
            c,l,b=e[order:order+3]
            obj=order//2
            pre=ok&(j>=c-30)&(j<c)
            ontime=bool(pre.any()and np.all(y[pre]==2))
            a=np.flatnonzero(ok&(j>=c)&(j<c+12)&(y==obj))
            z=np.flatnonzero(ok&(j>=l)&(j<l+12)&(y==2))
            grasp=bool(len(a));release=bool(len(z))
            held=False;stable=False
            if grasp:
                end=j[z[0]] if release else l
                mask=ok&(j>=j[a[0]])&(j<end)
                held=bool(mask.any() and (y[mask]==obj).all())
            if release:
                mask=ok&(j>=j[z[0]])&(j<min(b-6,l+45))
                stable=bool(mask.any()and (y[mask]==2).all())
            good=bool(held and release and stable)
            next_obj=1-obj
            next_idx=np.flatnonzero(ok&(j>=b)&(j<b+12)&(y==next_obj))
            nxt=bool(len(next_idx))
            post=ok&(j>=l)&(j<min(b-6,l+45))
            reverse=bool(release and not stable)
            row=dict(episode=ep,object=obj,approach=ontime,grasp=grasp,hold=held,
                release=release,valid_release=bool(held and release),steady=good,
                reverse=reverse,next=nxt,segment=bool(ontime and good),
                early_frames=int((y[pre]!=2).sum()),hold_bad=int((y[ok&(j>=c+12)&(j<l)]!=obj).sum()))
            segments.append(row);pair.append(row['segment'])
        full.append(int(all(pair)))
    n=len(segments);nrec=len(items)
    count={k:sum(int(r[k]) for r in segments) for k in segments[0] if k not in ('episode','object')}
    count.update(full=sum(full),episodes=len(full),segments=n,hit=sum(t[0]for t in items),kept=sum(t[1]for t in items),
        opportunity=nrec,complete=sum(t[2]for t in items),kept_complete=sum(t[1]*t[2] for t in items),
        errors=error,valid=int(d['ok'].sum()),actual_events=raw,reference_events=refs,event_hits=hits)
    val=.25*count['full']/len(full)+.15*count['approach']/n+.15*count['hold']/n
    val+=.20*count['steady']/n+.15*count['kept']/nrec+.10*count['next']/n
    row=dict(counts=count,score=round(val,10))
    if record:row.update(per_object=segments,correction=items)
    return row
