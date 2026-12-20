"""Train through a six-call local kinematic response. No controller changes."""
from mixture_data import *
from short_response import samples,kernel
from actuation_data import LIMITS,JOINT_TRACKING_LIMIT,B3_MIN_STEP_FACTOR,B3_SLOWDOWN_START
from i1_eef_ik import DH,TIP_MM
from support import ROSTER

def xyz(q):
    # Vectorized nominal FK using the same modified DH convention as the archive.
    x,y,z=map(float,TIP_MM)
    for i in range(5,-1,-1):
        off,b,a,d=map(float,DH[i])
        t=q[...,i]+math.radians(off)
        c,s=math.cos(math.radians(b)),math.sin(math.radians(b))
        ct,st=t.cos(),t.sin()
        u=ct*x-st*y
        v=st*x+ct*y
        x,y,z=u+a,v*c-(z+d)*s,v*s+(z+d)*c
    return torch.stack([x,y,z],-1)

def record(t,ix,weights):
    origin=t.u[ix-1]
    n=len(ix)
    a=np.arange(7)
    steps=ix[:,None]+a
    free=[];sensitivity=[]
    for j,w in enumerate(weights):
        look=t.look[j][steps]
        assert look.min()>=0
        initial=t.u[look[:,0]]
        tail=t.u[np.minimum(look,ix[:,None,None]-1)]
        change=((tail-initial[:,None])*w).sum(2)
        free.append((t.signal(j)[ix]-origin)[:,None]+change)
        sensitivity.append(np.stack([((look==ix[:,None,None]+k)[...,None]*w).sum(2)for k in range(6)],2))
    times=t.t[steps[:,:6]]-t.t[steps[:,:6]-1]
    return [origin,np.stack(free,2),np.stack(sensitivity,2),times/1.e9]

class Response(Mixture):
    def __init__(self,orig,sp,head):
        super().__init__(orig,sp,head)
        old=samples('train')
        w,info=kernel(old)
        real=[];batch=[]
        for k,t in zip(ON if sp=='train'else HOLD,old if sp=='train'else samples('val')):
            ids=np.flatnonzero((orig.groups==100+ROSTER.index(k))&orig.nat)
            a,b=t.segment
            assert b<=len(ids)
            ix=t.windows(6)
            seq=ids[ix[:,None]+np.arange(6)]
            assert np.allclose(t.q[:b],self.q[ids[:b]],atol=.0001)
            batch.append(record(t,ix,w))
            real.append(seq)
        rows=np.vstack(real);n=len(rows)
        origin,free,observe,dt=[np.concatenate(p)for p in zip(*batch)]
        # A second set has an initially stationary arm and a range of offsets.
        # Keep one action fixed for six queries to test sensitivity near each pose.
        rng=np.random.default_rng(210 if sp=='train'else 211)
        ref=self.points
        valid=(self.x[ref,1]>106)&(self.x[ref,1]<196)
        lim=np.deg2rad(np.array(LIMITS))
        valid&=((self.q[ref]>=lim[:,0])&(self.q[ref]<=lim[:,1])).all(-1)
        probe=rng.choice(ref[valid],size=min(2*n,len(ref[valid])),replace=False)
        ix=rng.integers(0,n,size=len(probe))
        self.true_n=n
        self.total_n=n+len(probe)
        self.h_seq=gpu(np.vstack([rows,np.repeat(probe[:,None],6,1)]))
        self.h_zero=gpu(np.vstack([origin,self.q[probe]])).float()
        self.h_free=gpu(np.concatenate([free,np.zeros_like(free[ix])])).float()
        self.h_obs=gpu(np.concatenate([observe,observe[ix]])).float()
        self.h_step=gpu(np.deg2rad(24.)*np.clip(np.vstack([dt,dt[ix]]),0,.05)).float()
        self.h_limits=gpu(lim).float()
        assert self.h_free.shape==(self.total_n,7,2,6)
        assert self.h_obs.shape==(self.total_n,7,2,6,6)
        self.h_all=gpu(np.arange(self.total_n))
        self.h_real=self.h_all<n
        self.h_params=dict(kernel=info,logged=n,rest=len(probe))
        err=abs(numpy(xyz(self.h_zero.double()))-fk(numpy(self.h_zero.double()))[0]).max()
        assert err<1e-8
    def h_roll(self,v,ids):
        # Differentiable projection of the original per-joint call map and
        # causal response. All physical feedback and safety checks remain external.
        origin=self.h_zero[ids]
        free=self.h_free[ids]
        obs=self.h_obs[ids]
        step=self.h_step[ids]
        prev=v[:,0]*0.
        seq=[]
        worst=prev
        for k in range(6):
            f=free[:,k]
            if k:
                f=f+(obs[:,k,:,:k]*torch.stack(seq,1)[:,None]).sum(2)
            q,m=f.unbind(1)
            worst=torch.maximum(worst,abs(prev-m))
            bound=step[:,k,None]
            wish=v[:,k]+q-prev
            base=prev+origin
            lo=torch.maximum(-bound,self.h_limits[:,0]-base)
            hi=torch.minimum(bound,self.h_limits[:,1]-base)
            y=torch.minimum(hi,torch.maximum(lo,wish))
            lead=torch.where(y<0,m-prev,prev-m)
            scale=((JOINT_TRACKING_LIMIT-lead)/(JOINT_TRACKING_LIMIT-B3_SLOWDOWN_START)).clamp(B3_MIN_STEP_FACTOR,1.)
            prev=prev+y*scale
            seq.append(prev)
        allcmd=torch.stack(seq,1)
        m0=origin+free[:,0,1]
        m6=origin+free[:,6,1]+(obs[:,6,1]*allcmd).sum(1)
        m3=origin+free[:,3,1]+(obs[:,3,1]*allcmd).sum(1)
        tips=xyz(torch.stack([m0,m3,m6,origin,prev+origin],1))
        return torch.stack([tips[:,1]-tips[:,0],tips[:,2]-tips[:,0],tips[:,4]-tips[:,3]],1),worst
    def h_predict(self,head,ids):
        z=self.z[self.h_seq[ids].reshape(-1)]
        mu,_,l=head.forward_fn(z)
        v=(modal(mu,l)[:,:6]*self.u).view(-1,6,6)
        return self.h_roll(v,ids)
    def h_draws(self,steps):
        gen=torch.Generator().manual_seed(698)
        sets=[torch.randint(0,self.true_n,(steps,56),generator=gen),
              torch.randint(self.true_n,self.total_n,(steps,40),generator=gen)]
        return torch.cat(sets,1).to(DEV)
    @torch.no_grad()
    def h_metrics(self,head):
        results=[self.h_predict(head,val)for val in self.h_all.split(256)]
        out,lead=[numpy(torch.cat(z))for z in zip(*results)]
        d={}
        for name,L in [('history',slice(None,self.true_n)),('rest',slice(self.true_n,None))]:
            a=out[L];g=lead[L]
            def stat(x):
                u,v,r=x.T
                return dict(x=avg(abs(u)),z=avg(abs(r)),move=avg(-v),direct=avg((abs(u)<2)&(abs(r)<2)&(v<-2)),
                      down=avg(r<-2),up=avg(r>2),side=avg(abs(u)>2),slow=avg(v>-5))
            d[name]=dict(n=len(a),three=stat(a[:,0]),six=stat(a[:,1]),cmd=stat(a[:,2]),
                        tracking=int((g.max(1)>JOINT_TRACKING_LIMIT).sum()))
        return d

def response_cost(head,b,ids,ratio):
    out,lead=b.h_predict(head,ids)
    h=lambda z:(1.+z.square()).sqrt()-1.
    def score(v,dist):
        x,y,z=v.unbind(1)
        pull=h(F.relu(y+dist))
        return .6*h(x)+.8*h(z)+.12*h(F.relu(abs(z)-1.2))+.27*pull
    c=score(out[:,1],8.4)+.45*score(out[:,0],3.1)+ratio*score(out[:,2],8.7)
    return c.mean()

def ranking(s):
    total=0.
    for part,weight in [('history',.68),('rest',.32)]:
        for k,f in [('three',.40),('six',1.),('cmd',.34)]:
            g=s[part][k]
            total+=weight*f*(.62*g['x']+.85*g['z']+1.4*(1.-g['direct'])+.55*g['down']+.5*g['up']+.25*g['side']+.76*g['slow']+.12*max(0.,(3. if k=='three'else 8.5)-g['move']))
    return total
