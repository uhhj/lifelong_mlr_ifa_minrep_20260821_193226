"""Matched contact and low-load variants, with the same frozen feature extractor."""
from distill_data import *
class EventSet(Retain):
    def __init__(self,orig,sp,head):
        super().__init__(orig,sp,head)
        pieces=[]
        for name in ('delay','pressure'):
            path=sp+'_'+name
            f=D/(path+'.pt')
            assert sha(f)==read(D/(path+'.json'))['sha']
            a=load(f)
            if name=='pressure':a['mode']+=10
            pieces.append(a)
        a={k:torch.cat([b[k] for b in pieces])for k in pieces[0]}
        off=len(self.q)
        self.paircode=np.r_[self.paircode,numpy(a['code'])+10]
        self.pairmode=np.r_[self.pairmode,numpy(a['mode'])]
        z=a['z'].to(DEV);q=numpy(a['q']).astype(float)
        r=numpy(a['ref']);g=geom(r,numpy(a['future']))
        labels=np.array([FREE,PULL,CLOSE,OPEN])[numpy(a["code"])]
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
        # For the original historical prefix, replace aperture-only early
        # pull labels with the synchronized load and movement landmarks.
        changes=[]
        for r in read(D/(sp+'_events.json')):
            c,k,pressure,stable,op,old,clear=r['landmarks']
            ii=np.flatnonzero((orig.groups==r['group'])&(orig.src==1)&orig.nat)
            assert len(ii)>=op
            for start,stop,cls in [(k,stable,CLOSE),(old,clear,OPEN)]:
                if stop<=start:continue
                m=np.isin(orig.row,ii[start:stop])&(orig.stage==(PULL if cls==CLOSE else EXIT))
                self.t[np.flatnonzero(m)]=cls
                changes.append(m.sum())
        self.label=gpu(self.t)
        self.stage=self.t
        self.special=gpu(self.paircode==10)
        self.contact=gpu((self.paircode==12)|(self.paircode==13))
    def pools(self):
        parts=super().pools()
        for code,n,name in [(10,14,'delayed handle'),(11,16,'synchronous'),(12,18,'settling'),
                            (13,14,'opening and release')]:
            mask=self.paircode==code
            if code==10:mask&=(self.pairmode!=3)
            parts.append((np.flatnonzero(mask),n,name))
        return parts
    @torch.no_grad()
    def preserve(self,base):
        h=copy.deepcopy(base)
        h.load_state_dict(candidate('distill')['model'])
        mu,_,l=rawhead(h,self.z)
        move=modal(mu,l)[:,:6]*self.u
        self.trusted=move
        self.advance=gpu(geom(self.q,self.q+numpy(move))).float()
        self.loaded=gpu((self.t==PULL)&(self.x[:,1]>100))
        self.recover=gpu(self.aug_app&(abs(self.error[:,0])>3.5))
        self.native_anchor=gpu(self.clean&(self.t==APP))
    def event_stats(self,arm):
        i=self.n
        a=estimates(self.q[i:],arm)
        c=self.paircode[i:];m=self.pairmode[i:]
        def score(w):
            x,y,z=a[w].T
            return dict(n=len(x),avgx=avg(abs(x)),avgz=avg(abs(z)),move=avg(norm(a[w])),
                outward=avg(y<-2),drag=avg(np.maximum(-y,0.)),
                clean=avg((y<-2)&(abs(x)<2)&(abs(z)<2)),up=avg(z>2.))
        return dict(contact=score(c==11),miss=score((c==10)&(m!=3)),delayed=score((c==10)&(m==3)),
            settling=score(c==12),opening=score((c==13)&(m>=10)),lag=score((c==13)&(m<10)))
