"""Freeze aligned predictions as the teacher. Old recordings only for training dynamics."""
from origin import *
from transition_bank import post_bank,post_z,POST
import railset
from train_axes import Chart
from train_wide import Wide
from railset import *
railset.load_bank=post_bank
railset.cache_z=post_z

def resample(pool,steps,n,seed):
    p=torch.tensor(np.flatnonzero(pool))
    assert len(p)>0
    return p[torch.randint(len(p),(steps,n),generator=torch.Generator().manual_seed(seed))].cuda()

class Context(Wide):
    def __init__(self,sp,base):
        super().__init__(sp,base)
        self.teacher_z=post_z(sp,'recent').cuda()
        R=calibrated(jacobian(self.q)[:,:3],'aligned')
        self.change=gpu(R.transpose(0,2,1)*U[None,:6,None]/U[None,None,:6]).float()
        self.z=self.teacher_z
        self.axis=gpu(self.loc).float()
        self.teacher(base)
        self.paired()
        self.augment()
    @torch.no_grad()
    def teacher(self,head):
        # Recompute the teacher using the previous *full* input and output transforms.
        m,_,l=rawhead(Chart(head,self),self.teacher_z)
        self.before=modal(m,l)[:,:6]*self.u
        self.mu=m[:,:,:6]
        self.ref_logits=l
        self.before_mm=geom(self.q,self.q+numpy(self.before))
        self.old=gpu(self.before_mm[:,:3]).float()
        self.err=norms(self.before_mm[:,:3])
        self.allfree=(self.st==FREE)
        self.transition=self.ty==POST
        self.anti=self.allfree&(self.err>1.2)
        self.release=np.zeros(len(self.q),bool)
        back=self.back
        groups=numpy(self.b['group'])
        for r in np.flatnonzero((self.st[:self.n]==OPEN)&(self.st[:self.n]!=np.roll(self.st[:self.n],1))):
            ids=np.arange(max(0,r-10),min(r+4,self.n))
            self.release[ids[groups[ids]==groups[r]]]=True
        self.release=self.release[back]&self.ok
        self.torelease=gpu(self.release)
        self.grip=gpu(self.held)
        self.lossflag=gpu(self.allfree)
        self.clsflag=gpu(self.gap&self.ok)
        self.native=gpu(self.natural)
        h=numpy(self.b['h'])[:,:,:6].astype(float)
        self.speed=gpu(self.loc-fk(h[:,-3])[0]).float()
        self.slow=gpu(self.loc-fk(h[:,-6])[0]).float()
        self.higherr=gpu(self.anti)
        self.select_input('base')
    def select_input(self,mode):
        assert mode=='base'
        self.z=self.teacher_z
    def paired(self):
        # Evidence-conditioned response. With logged increments this algebra
        # gives measured signals at every step exactly. The previous analytic
        # response is retained as the control condition.
        prior_rows=samples(self.sp)
        self.ideal=self.h_free.clone()
        self.pairfree=self.h_free.clone()
        pos=0
        for t in prior_rows:
            ix=t.windows(6)
            ii=ix[:,None]+np.arange(7)
            v=np.stack([t.q[ii],t.m[ii]],2)
            d=gpu(v-t.u[ix-1,None,None]).float()
            if not len(ix):continue
            cmd=gpu(t.u[ii[:,:6]]-t.u[ix-1,None]).float()
            sl=slice(pos,pos+len(ix))
            assert abs(numpy(self.h_zero[sl])-t.u[ix-1]).max()<.00001
            known=(self.h_obs[sl]*cmd[:,None,None]).sum(3)
            self.pairfree[sl]=d-known
            assert torch.allclose(self.pairfree[sl]+known,d,rtol=1.e-4,atol=2.e-7)
            pos+=len(ix)
        assert pos==self.true_n
        self.cond='observed'
        self.set_history(1.)
    def set_history(self,ratio):
        self.h_free=self.ideal+(self.pairfree-self.ideal)*ratio
    def augment(self):pass
    def draws(self,n):
        base,times=super().draws(n)
        assert self.schedule['samples']==val('intermediate_plan')['train']['samples']
        assert self.schedule['sequential']==val('intermediate_plan')['train']['sequential']
        extra=[]
        for k,(mask,count,tag) in enumerate([(self.transition,48,'transition'),(self.anti,48,'teacher_errors'),
            (self.held&self.release,28,'near_release'),(self.pairs&self.extra.cpu().numpy(),36,'motion_offsets')]):
            extra.append(resample(mask,n,count,30512+k))
            self.schedule['pools'].append([tag,int(mask.sum()),count])
        ids=torch.cat([base,*extra],1)
        self.schedule.update(batch=ids.shape[1],original=self.schedule['samples'],samples=hash_arr(ids))
        return ids,times
    def h_predict(self,net,idx):
        head=net.head if isinstance(net,Chart) else net
        seq=self.h_seq[idx].flatten()
        m,_,l=Chart(head,self,seq).forward_fn(self.z[seq])
        return self.h_roll((modal(m,l)[:,:6]*self.u).view(-1,6,6),idx)
    @torch.no_grad()
    def examine(self,head):
        tr=self.sp
        print(tr,len(self.q),self.true_n,self.total_n,self.n,flush=True)
        print('allfree',int(self.allfree.sum()),'anti',int(self.anti.sum()))
        print('q',self.b['h'].shape,'z',self.z.shape,'component',self.mu.shape)
        for k in [0.,1.]:
            self.set_history(k)
            a=self.h_metrics(head)
            print(tr,k,a['history']['six'],a['history']['cmd'])
        full=[]
        for sl in self.h_all[:self.true_n].split(192):
            d,_=self.h_predict(head,sl)
            full.append(numpy(d[:,1]))
        x=np.vstack(full);n=self.true_n
        rows=numpy(self.h_seq[:n,0]);xyz0=self.loc[rows]
        v=numpy(self.speed[rows])
        for axis in [0,1,2]:
            z=xyz0[:,axis]
            masks=np.array_split(z.argsort(),4)
            print('by pose',axis,[rnd([z[m].mean(),v[m,2].mean(),x[m,2].mean(),(x[m,2]<-2).mean(),(x[m,2]>2).mean()],2) for m in masks])
        print('empty_error',stats(self.err[self.tests]))
        print('low width by phase',[(j,int(np.sum((self.st==j)&(self.width<6.1)&self.natural)))for j in range(7)])
        if self.sp=='train':
            self.draws(1800)
            print('batch',self.schedule,flush=True)
        print('memory',torch.cuda.max_memory_reserved()//1048576)
if __name__=='__main__':
    begin()
    h=source_model().policy_head
    for sp in ['val','train']:
        b=Context(sp,h)
        b.examine(h)
        del b
    assert verify()
    print('PASS BANK')
