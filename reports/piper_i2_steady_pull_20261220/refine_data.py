"""Second pass. Preserve Steady anchors and add signed lateral and unloading examples."""
from study import *
from refine_features import reftraj
class More:
    def __init__(self,orig,sp,head):
        self.base=orig
        path=sp+'_refined'
        assert sha(D/(path+'.pt'))==read(D/(path+'.json'))['sha']
        pack=load(D/(path+'.pt'))
        def arr(k):return numpy(pack[k])
        self.u=orig.u
        self.n=len(orig.q)
        self.z=torch.cat([orig.z,pack['z'].to(DEV)])
        self.q=np.vstack([orig.q,arr('q').astype(float)])
        self.t=np.r_[orig.stage,arr('stage')]
        self.aug=arr('k')
        self.label=gpu(self.t)
        self.teach=torch.cat([orig.teach,gpu(np.ones(len(pack['q']),bool))])
        with torch.no_grad():
            mu,_,l=rawhead(head,self.z[self.n:])
            self.l0=torch.cat([orig.l0,l])
            self.m0=torch.cat([orig.m0,mu[:,:,:6]])
            self.anchor=torch.cat([orig.anchor,modal(mu,l)[:,:6]*self.u])
        self.j=torch.cat([orig.j,gpu(jacobian(self.q[self.n:])).float()])
        self.x=fk(self.q)[0]
        self.ref=np.vstack([numpy(orig.b['reference'])[:,:6],arr('original')])
        self.goal=np.vstack([numpy(orig.info['ref']),geom(arr('original'),arr('future'))])
        self.orig_geom=np.vstack([numpy(orig.info['step']),geom(arr('original'),arr('future'))])
        self.field=np.r_[orig.src>0,np.ones(len(pack['q']),bool)]
        self.real_app=(self.t==APP)&self.field
        self.clean=np.r_[orig.nat,self.aug==0]
        self.nonempty=np.r_[orig.good,np.ones(len(pack['q']),bool)]
        self.indices=np.arange(len(self.q))
        self.new=self.indices>=self.n
        self.guide=reftraj(self.x[:,1])
        self.error=(self.x-self.guide)
        self.stage=self.t
        self.actual_miss=self.new&self.clean&(self.t==FREE)
        self.inrange=self.real_app&(self.x[:,1]>=130)&(self.x[:,1]<=190)
        self.aug_app=self.inrange&self.new
        self.base_delta=fk(self.q+numpy(self.anchor))[0]-self.x
    def pools(self):
        parts=[(pool,n,label)for pool,n,label in self.base.pools()]
        def add(m,n,label):
            i=np.flatnonzero(m)
            assert len(i)>0,label
            parts.append((i,n,label))
        add(self.aug_app&(self.error[:,0]>3),14,'positive X recovery')
        add(self.aug_app&(self.error[:,0]<-3),14,'negative X recovery')
        add(self.inrange&self.clean,8,'native lateral approach')
        add((self.t==CLOSE)&self.new,6,'varied settling')
        add((self.t==PULL)&self.new,16,'varied pull')
        add((self.t==OPEN)&self.new,6,'extended release')
        add(self.actual_miss,4,'low-load observed context')
        add((self.t==FREE)&self.new&~self.clean,6,'low-load mixed context')
        return parts
    def batches(self,steps):
        gen=torch.Generator().manual_seed(8087)
        return torch.cat([torch.from_numpy(p)[torch.randint(len(p),(steps,n),generator=gen)]for p,n,_ in self.pools()],1).to(DEV)
    def prepare(self,gain,stability):
        k=self.t;old=self.base
        desired=self.goal.copy()
        x=self.x
        diff=x-fk(self.ref)[0]
        extra=(k==APP)&self.new
        # The median of the training trajectories provides offline correction labels.
        # Supervise the signed difference without changing the forward pass.
        lead=reftraj(x[:,1]+5.)-self.guide
        baseerr=self.error
        raw=self.orig_geom
        desired[extra,0]=.18*lead[extra,0]-gain*baseerr[extra,0]
        desired[extra,1]=.30*raw[extra,1]+.7*lead[extra,1]
        desired[extra,2]=.28*raw[extra,2]+.72*lead[extra,2]-.10*baseerr[extra,2]
        desired[extra,3:]-=.075*geom(self.ref[extra],self.q[extra])[:,3:]
        close=k==CLOSE
        desired[close,0]=.05*raw[close,0]-.012*diff[close,0]
        desired[close,1]=.24*raw[close,1]+.076*(215.-(x[close,1]-diff[close,1]))
        desired[close,2]=.04*raw[close,2]+.020*(22.-x[close,2])
        desired[close,3:]=.22*raw[close,3:]
        rail=read(D/'reference.json')
        pull=k==PULL
        flow=np.interp((x-diff)[pull,1],rail['grid'],rail['flow'])
        desired[pull,0]=.045*raw[pull,0]-.005*diff[pull,0]
        desired[pull,1]=.33*raw[pull,1]+.64*flow
        desired[pull,2]=.035*raw[pull,2]+.009*(rail['level']-x[pull,2])
        desired[pull,3:]=raw[pull,3:]*stability
        wait=k==OPEN
        desired[wait]=raw[wait]*.04
        desired[wait,2]=.007*(rail['level']-x[wait,2])
        lost=k==FREE
        desired[lost]=0.
        desired[lost,2]=.1
        selected=numpy(self.teach)
        v=numpy(self.anchor).copy()
        q=self.q[selected];goal=desired[selected]
        dq=inverse(q,goal)
        dq+=inverse(q+dq,goal-geom(q,q+dq))
        v[selected]=dq
        return gpu(v).float(),gpu(geom(self.q,self.q+v)).float()
    def extra_scores(self,arm):
        i=self.n
        dx=estimates(self.q[i:],arm)
        err=self.error[i:,0]
        x,y,z=dx.T
        mask=self.aug_app[i:]
        def bucket(m):
            return dict(n=int(m.sum()),correct=avg(abs(err[m]+x[m])<abs(err[m])),xabs=avg(abs(x[m])),
                  down=avg(z[m]<0),early_lift=avg(z[m]>5),forward=avg(y[m]>0))
        def segment(m):
            return dict(n=int(m.sum()),xabs=avg(abs(x[m])),zabs=avg(abs(z[m])),move=avg(norm(dx[m])),
                 lift=avg(z[m]>2),down=avg(z[m]<-2),out=avg(y[m]<-2),drag=avg(np.maximum(-y[m],0)),
                 joint=avg((y[m]<-2)&(abs(x[m])<2)&(abs(z[m])<2)))
        mid=(self.t[i:]==PULL)&((self.x[i:,1]>100)&(self.x[i:,1]<180))
        return dict(positive=bucket(mask&(err>5)),negative=bucket(mask&(err< -5)),
                empty=segment(self.actual_miss[i:]),proxy=segment((self.t[i:]==FREE)&(self.aug>0)),
                middle=segment(mid),closing=segment(self.t[i:]==CLOSE),opening=segment(self.t[i:]==OPEN))
