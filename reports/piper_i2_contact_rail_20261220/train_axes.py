"""Learn in an orthonormal chart. The prior GMM and the gripper head keep their shapes."""
import train_wide as tw
import train_rail as tr
from objective import *
from arm_axes import AXES,basis,audit
class Chart:
    def __init__(self,head,b,ids=None):
        self.head=head
        self.b=b
        self.ids=ids
        self.i=0
    def forward_fn(self,z):
        u,s,l=self.head.forward_fn(z)
        if self.b.change is None:return u,s,l
        if self.ids is None:
            m=self.b.change[self.i:self.i+len(z)]
            self.i+=len(z)
        else:m=self.b.change[self.ids]
        delta=(u[:,:,:6,None]*m[:,None]).sum(2)
        return torch.cat([delta,u[:,:,6:]],-1),s,l

class OnAxes(tw.Wide):
    def __init__(self,sp,head):
        super().__init__(sp,head)
        self.change=None
        self.matrix={}
        self.report={}
        J=jacobian(self.q)[:,:3]
        for method in ('z','zx'):
            r=basis(J,method)
            self.report[method]=audit(J,method)
            # Right multiply normalized row vectors by diag(unit)*R.T/diag(unit).
            M=r.transpose(0,2,1)*U[None,:6,None]/U[None,None,:6]
            self.matrix[method]=gpu(M).float()
    def select(self,mode):
        name,method=AXES[mode]
        self.change=self.matrix[method]
        super().select(name)
    def h_predict(self,head,ids):
        net=head.head if isinstance(head,Chart) else head
        sel=self.h_seq[ids].reshape(-1)
        mu,_,l=Chart(net,self,sel).forward_fn(self.z[sel])
        v=(modal(mu,l)[:,:6]*self.u).view(-1,6,6)
        return self.h_roll(v,ids)

def evaluate(head,b):
    return compare(Chart(head,b),b)
def axis_loss(net,b,ids,times,cfg):
    return tw.wide_loss(Chart(net,b,ids),b,ids,times,cfg)
def prepare():
    tw.prepare()
    tr.FAMILY='axes'
    tr.PLANS={k:dict(mode=k,lr=.000052,layers=3,loss=[2.,2.,1.22,5.35,.92,.71,1.23])for k in AXES}
    deps=tr.dependencies
    tr.dependencies=lambda:dict(deps(),**{n:sha(OUT/n)for n in ['arm_axes.py','train_axes.py']})
    tr.Bank=OnAxes
    tr.compare=evaluate
    tr.compute=axis_loss
    tr.fit.__defaults__=(axis_loss,)
if __name__=='__main__':
    prepare()
    if sys.argv[1]=='smoke':
        tr.smoke()
        assert val('axes_plan')['train']==val('wide_plan')['train']
    else:
        assert sys.argv[1]=='fit'
        tr.run()
