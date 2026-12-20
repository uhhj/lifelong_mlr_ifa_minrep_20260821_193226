"""Matched contact and low-load variants, with the same frozen feature extractor."""
from refine_data import *
class Balanced(More):
    def __init__(self,orig,sp,head):
        super().__init__(orig,sp,head)
        f=D/(sp+'_pairs.pt')
        assert sha(f)==read(D/(sp+'_pairs.json'))['sha']
        a=load(f)
        off=len(self.q)
        self.paircode=np.r_[np.full(off,-1),numpy(a['code'])]
        self.pairmode=np.r_[np.full(off,-1),numpy(a['mode'])]
        z=a['z'].to(DEV);q=numpy(a['q']).astype(float)
        r=numpy(a['ref']);g=geom(r,numpy(a['future']))
        labels=np.array([FREE,PULL,APP])[self.paircode[off:]]
        self.z=torch.cat([self.z,z])
        self.q=np.vstack([self.q,q])
        self.t=np.r_[self.t,labels];self.stage=self.t
        self.aug=np.r_[self.aug,6+self.pairmode[off:]]
        self.label=gpu(self.t)
        self.teach=torch.cat([self.teach,gpu(np.ones(len(q),bool))])
        with torch.no_grad():
            mu,_,l=rawhead(head,z)
            self.l0=torch.cat([self.l0,l])
            self.m0=torch.cat([self.m0,mu[:,:,:6]])
            self.anchor=torch.cat([self.anchor,modal(mu,l)[:,:6]*self.u])
        self.j=torch.cat([self.j,gpu(jacobian(q)).float()])
        self.x=fk(self.q)[0]
        self.ref=np.vstack([self.ref,r])
        self.goal=np.vstack([self.goal,g])
        self.orig_geom=np.vstack([self.orig_geom,g])
        self.field=np.r_[self.field,np.ones(len(q),bool)]
        self.real_app=(self.t==APP)&self.field
        self.clean=np.r_[self.clean,np.zeros(len(q),bool)]
        self.nonempty=np.r_[self.nonempty,np.ones(len(q),bool)]
        self.indices=np.arange(len(self.q))
        self.new=self.indices>=self.n
        self.guide=reftraj(self.x[:,1])
        self.error=self.x-self.guide
        self.actual_miss=self.new&self.clean&(self.t==FREE)
        self.inrange=self.real_app&(self.x[:,1]>=130)&(self.x[:,1]<=190)
        self.aug_app=self.inrange&self.new
        self.base_delta=fk(self.q+numpy(self.anchor))[0]-self.x
    def pools(self):
        parts=list(self.base.pools())
        def add(m,n,label):
            i=np.flatnonzero(m)
            assert len(i)>0,label
            parts.append((i,n,label))
        native=self.paircode<0
        for sign in (1,-1):
            approach=self.aug_app&(self.error[:,0]*sign>3)
            add(approach&native,13,'signed approach '+str(sign))
            add(approach&~native,12,'new signed histories '+str(sign))
        add(self.inrange&self.clean,8,'original approach')
        add((self.t==CLOSE)&self.new,9,'settling')
        add((self.t==PULL)&self.new&native,12,'varied pull')
        add((self.t==OPEN)&self.new,10,'extended opening')
        add(self.actual_miss,1,'real low load')
        add((self.t==FREE)&native&self.new&~self.clean,2,'mixed low load')
        for i in range(3):
            add((self.paircode==1)&(self.pairmode==i),14,'held variant '+str(i))
        add((self.paircode==0)&(self.pairmode>0),4,'paired low-load')
        # Same-image, tiny-width negatives are diagnostic only.
        return parts
    def prepare(self,gain,spin):
        v,g=super().prepare(gain,spin)
        ids=np.flatnonzero((self.t==PULL)&numpy(self.teach))
        q=self.q[ids];rr=fk(self.ref[ids])[0]
        rail=read(D/'reference.json')
        flow=np.interp(rr[:,1],rail['grid'],rail['flow'])
        desired=numpy(g)[ids].copy()
        # Continue along the demonstrated opening axis, including disturbed
        # histories. Only the offline supervision is changed.
        desired[:,1]=.70*desired[:,1]+.30*flow
        early=rr[:,1]>100
        desired[early,1]=np.minimum(desired[early,1],.55*flow[early]-1.8)
        dq=inverse(q,desired)
        dq+=inverse(q+dq,desired-geom(q,q+dq))
        j=gpu(ids)
        v[j]=gpu(dq).float()
        g[j]=gpu(geom(q,q+dq)).float()
        return v,g
    def extra_scores(self,arm):
        p=super().extra_scores(arm)
        i=self.n
        v=estimates(self.q[i:],arm)
        x,y,z=v.T
        a=self.paircode[i:];k=self.pairmode[i:]
        m=(a==1)&(self.x[i:,1]>100)
        d=(a==0)&(k>0)
        p['paired']=dict(n=int(m.sum()),along=avg(y[m]<-2),xz=avg(abs(x[m])+abs(z[m])),
                 aligned=avg((y[m]<-2)&(abs(x[m])<2)&(abs(z[m])<2)),atrest=avg(norm(v[d])),
                 sameimage=avg(norm(v[(a==0)&(k==0)])),held=avg(norm(v[a==1])))
        return p
