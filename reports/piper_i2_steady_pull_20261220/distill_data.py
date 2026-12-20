"""Use the first pass longitudinal motion as a teacher for varied histories."""
from stress_data import *
from freeze_pull import candidate
class Retain(Stress):
    def pools(self):
        # Keep free examples from the original distribution. Avoid multiplying
        # ambiguous wrist-only substitutes labeled as if contact were known.
        parts=list(self.base.pools())
        def add(m,n,label):
            p=np.flatnonzero(m)
            assert len(p)
            parts.append((p,n,label))
        for sign,prob in ((1,18),(-1,23)):
            add(self.aug_app&(self.error[:,0]*sign>3.5),prob,'recenter '+str(sign))
        add(self.inrange&self.clean,7,'native alignment')
        add((self.t==CLOSE)&self.new,7,'settling')
        add((self.t==PULL)&self.new,32,'shifted travel')
        add((self.paircode==6)&(self.pairmode==0),16,'loaded offset wrist')
        add((self.t==OPEN)&self.new&(~self.disturbed),8,'release')
        add(self.paircode==8,9,'release after delay')
        return parts
    @torch.no_grad()
    def preserve(self,base):
        h=copy.deepcopy(base)
        h.load_state_dict(candidate()['model'])
        mu,_,l=rawhead(h,self.z)
        move=modal(mu,l)[:,:6]*self.u
        self.trusted=move
        out=geom(self.q,self.q+numpy(move))
        self.advance=gpu(out).float()
        self.loaded=gpu((self.t==PULL)&(self.x[:,1]>100))
        self.recover=gpu(self.aug_app&(abs(self.error[:,0])>3.5))
        self.native_anchor=gpu(self.clean&(self.t==APP))
    def prepare(self,gain,spin):
        v,g=super().prepare(gain,spin)
        # For motion along the rail, the first teacher has useful evidence.
        select=np.flatnonzero((self.t==PULL)&numpy(self.teach))
        q=self.q[select]
        a=numpy(g)[select].copy()
        b=numpy(self.advance)[select,1]
        a[:,1]=.76*a[:,1]+.24*np.minimum(b,a[:,1])
        a[:,2]*=.50
        v1=inverse(q,a)
        v1+=inverse(q+v1,a-geom(q,q+v1))
        i=gpu(select)
        v[i]=gpu(v1).float();g[i]=gpu(geom(q,q+v1)).float()
        return v,g
    def longitudinal(self,head,arm):
        i=self.n;t=self.t[i:]
        v=estimates(self.q[i:],arm)
        base=numpy(self.advance)[i:,:3]
        index=(t==PULL)&(base[:,1]<-3.)&(self.x[i:,1]>100)
        z=v[index];x,y,h=z.T
        return dict(n=int(index.sum()),reversal=avg(y>=0),slower=avg(y>base[index,1]+2.),
            transverse=avg(abs(x)+abs(h)),keep=avg(y<-3.),slack=avg(np.maximum(y-base[index,1],0)))
