"""Matched contact and low-load variants, with the same frozen feature extractor."""
from balanced import *
class Stress(Balanced):
    def __init__(self,orig,sp,head):
        super().__init__(orig,sp,head)
        f=D/(sp+'_stress.pt')
        assert sha(f)==read(D/(sp+'_stress.json'))['sha']
        a=load(f)
        off=len(self.q)
        self.paircode=np.r_[self.paircode,numpy(a['code'])+5]
        self.pairmode=np.r_[self.pairmode,numpy(a['mode'])]
        z=a['z'].to(DEV);q=numpy(a['q']).astype(float)
        r=numpy(a['ref']);g=geom(r,numpy(a['future']))
        labels=np.array([FREE,PULL,APP,OPEN])[numpy(a["code"])]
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
        self.sub=load(D/'bank.pt')[sp]
        self.disturbed=self.paircode>=5
    def pools(self):
        # Use the same budget for every member of this family.
        parts=super().pools()
        def add(m,n,label):
            k=np.flatnonzero(m);assert len(k)>0
            parts.append((k,n,label))
        add(self.paircode==6,54,'contact context')
        add((self.paircode==5)&(self.pairmode!=2),12,'low-load context')
        add(self.paircode==8,15,'opening context')
        add((self.paircode==7)&(self.error[:,0]>3),7,'rightward offset')
        add((self.paircode==7)&(self.error[:,0]<-3),12,'leftward offset')
        return parts
    def prepare(self,gain,spin):
        v,g=super().prepare(gain,spin)
        ids=np.flatnonzero((self.t==PULL)&numpy(self.teach))
        q=self.q[ids];rr=fk(self.ref[ids])[0]
        desired=numpy(g)[ids].copy()
        early=rr[:,1]>104
        desired[early,1]=np.minimum(desired[early,1],-5.8)
        desired[:,0]*=.40;desired[:,2]*=.32
        dq=inverse(q,desired)
        dq+=inverse(q+dq,desired-geom(q,q+dq))
        j=gpu(ids)
        v[j]=gpu(dq).float();g[j]=gpu(geom(q,q+dq)).float()
        return v,g
    def stress_scores(self,head,arm):
        scores={}
        i=self.n
        def group(a):
            x,y,z=a.T
            return dict(n=len(y),out=avg(y<-2),strong=avg(y<-4),
                   stable=avg((y<-2)&(abs(x)<2)&(abs(z)<2)),advance=avg(-y),
                   transverse=avg(abs(x)+abs(z)),drift=avg(norm(a)))
        for k in ['travel','offset','miss']:
            v=self.sub[k]
            u,_,l=rawhead(head,v['z'].to(DEV))
            dq=numpy(modal(u,l)[:,:6]*self.u)
            scores[k]=group(estimates(numpy(v['hist'])[:,-1,:6],dq)[numpy(v['focus'])])
        a=estimates(self.q[i:],arm)
        mask=self.paircode[i:]
        for lab,t in [('hold',6),('low',5),('clear',8)]:
            use=(mask==t)
            if lab=='low':use&=self.pairmode[i:]!=2
            scores[lab]=group(a[use])
        return scores
