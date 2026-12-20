"""Train alternative mixture components on contact, and audit transfer on older motions."""
from retention_data import *
class Mixture(Rehearsal):
    def __init__(self,orig,sp,head):
        super().__init__(orig,sp,head)
        # Plus the original full distribution of demonstration anchors.
        # Emphasize the early cube carry when grip is at the wood opening.
        keep=(orig.stage==LATE)&(orig.src==1)&orig.nat&orig.good
        grip=numpy(orig.b['q'])[:,6]
        self.transfer_ids=np.flatnonzero(keep&(grip>=29.)&(grip<=45.))
        self.full_later=np.flatnonzero(keep)
        self.earlier=gpu(np.r_[keep,np.zeros(len(self.q)-len(keep),bool)])
        self.truth=gpu(np.zeros((len(self.q),6),'f'))
        self.truth[:len(orig.q)]=orig.FU
        self.points=np.flatnonzero((self.t==PULL)&(self.x[:,1]>98)&
                            (self.x[:,1]<224)&numpy(self.teach))
        self.moving=np.flatnonzero(keep&(np.abs(np.degrees(numpy(orig.anchor)[:,3]))>1.8))
    def pools(self):
        pools=super().pools()
        return pools+[(self.transfer_ids,18,'historical cube positions'),
            (self.moving,14,'historical wrist motion'),(self.points,30,'contact branches')]
    @torch.no_grad()
    def mixture_metrics(self,head):
        i=self.points
        mu,_,l=rawhead(head,self.z[gpu(i)])
        weight=numpy(l.softmax(-1))
        ids=numpy(l.topk(2,dim=1).indices)
        v=numpy(mu[:,:,:6]*self.u)
        q=self.q[i]
        diff=fk(q[:,None]+v)[0]-fk(q)[0][:,None]
        x,y,z=diff.transpose(2,0,1)
        j=np.arange(len(i))
        margin=weight[j,ids[:,0]]-weight[j,ids[:,1]]
        ax=abs(x[j,ids[:,0]]-x[j,ids[:,1]])
        az=abs(z[j,ids[:,0]]-z[j,ids[:,1]])
        close=margin<.15
        worst=np.max((abs(x)>2.)|(abs(z)>2.),1)
        err=(abs(x)>2.)|(abs(z)>2.)
        risk=(err[j,ids[:,0]]|err[j,ids[:,1]])
        mus,_,ll=rawhead(head,self.z[gpu(self.moving)])
        post=numpy(modal(mus,ll)[:,:6]*self.u)
        goal=numpy(self.truth)[self.moving]
        err_axis=abs(np.degrees(post-goal))
        return dict(n=len(i),near=int(close.sum()),near_sum=avg((ax+az)[close]),near_risk=avg(risk[close]),
             risk=avg(risk),max_event=avg(worst),expected=avg(((abs(x)+abs(z))*weight).sum(1)),
             joint_x=avg(ax),joint_z=avg(az),late_n=len(post),later_deg=avg(err_axis),j4_deg=avg(err_axis[:,3]))
