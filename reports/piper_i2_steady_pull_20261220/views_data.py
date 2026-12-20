"""Matched contact and low-load variants, with the same frozen feature extractor."""
from events_data import *
class Disambiguate(EventSet):
    def __init__(self,orig,sp,head):
        super().__init__(orig,sp,head)
        f=D/(sp+'_contrast.pt')
        assert sha(f)==read(D/(sp+'_contrast.json'))['sha']
        a=load(f)
        off=len(self.q)
        self.paircode=np.r_[self.paircode,numpy(a['code'])+20]
        self.pairmode=np.r_[self.pairmode,numpy(a['mode'])]
        z=a['z'].to(DEV);q=numpy(a['q']).astype(float)
        r=numpy(a['ref']);g=geom(r,numpy(a['future']))
        labels=np.array([FREE,PULL,LATE,OPEN])[numpy(a["code"])]
        self.z=torch.cat([self.z,z])
        self.q=np.vstack([self.q,q])
        self.t=np.r_[self.t,labels];self.stage=self.t
        self.aug=np.r_[self.aug,22+self.pairmode[off:]]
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
        self.teach[gpu(self.t==LATE)]=False
        self.special=gpu(self.paircode==10)
        self.contact=gpu((self.paircode==12)|(self.paircode==13))
        self.conflict=gpu((self.paircode==20)|(self.paircode==23))
        self.cube=gpu(self.paircode==22)
    def pools(self):
        parts=super().pools()
        for code,n,label in [(20,16,'mismatched wrist'),(21,18,'held handle context'),
                               (22,19,'real cube grasp'),(23,17,'opening with shifted context')]:
            ids=np.flatnonzero(self.paircode==code)
            assert len(ids)>0
            parts.append((ids,n,label))
        return parts
    def view_scores(self,arm):
        i=self.n
        dx=estimates(self.q[i:],arm)
        b=self.base_delta[i:];code=self.paircode[i:]
        def calc(n):
            k=code==n
            v=dx[k];x,y,z=v.T
            return dict(n=len(x),side=avg(abs(x)),lift=avg(abs(z)),mean=avg(norm(v)),
                 dev=avg(norm(v-b[k])),out=avg(y<-2),clean=avg((y<-2)&(abs(x)<2)&(abs(z)<2)))
        return {k:calc(20+i)for i,k in enumerate(('mistake','held','cube','release'))}
