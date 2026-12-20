"""Study the local chart and stronger preservation of transverse approach."""
import train_axes as ta
from train_axes import Chart,tr,tw
from objective import *
from local_axes import *
class LocalData(ta.OnAxes):
    def __init__(self,sp,base):
        tw.Wide.__init__(self,sp,base)
        self.change=None
        self.matrix={}
        self.report={}
        J=jacobian(self.q)[:,:3]
        for method in sorted(set(v[1]for v in LOCAL.values())):
            r=rotation(J,method)
            self.report[method]=evidence(J,method)
            M=r.transpose(0,2,1)*U[None,:6,None]/U[None,None,:6]
            self.matrix[method]=gpu(M).float()
    def select(self,mode):
        enc,method=LOCAL[mode]
        self.change=self.matrix[method]
        tw.Wide.select(self,enc)
def preserve(head,b,ids,times,cfg):
    net=Chart(head,b,ids)
    value,terms=tw.wide_loss(net,b,ids,times,cfg)
    mu,_,l=net.forward_fn(b.z[ids])
    v=modal(mu,l)[:,:6]*b.u
    q=b.pose[ids]
    dx=xyz(q+v)-xyz(q)
    x,y,z=dx.unbind(1)
    error=dx-b.want[ids,:3]
    app=b.stage[ids]==APP
    free=b.stage[ids]==FREE
    loaded=b.stage[ids]==PULL
    # Make side/approach drift expensive even if the arm is well aligned.
    app_loss=5.6*h(2.2*error[:,0])+1.7*h(error[:,1]*1.44)+1.95*h(error[:,2]*1.63)
    # Center both tails on empty windows, including the opposite (pushing) error.
    empty_loss=.84*(dx**2).sum(1)+.49*h(F.relu(y)*2.4)
    keep=.93*h(x*2.)+.38*h(z*1.8)
    loss=value+(app*app_loss+free*empty_loss+loaded*keep).mean()
    return loss,torch.cat([loss.detach()[None],terms[1:]])
def prepare():
    ta.prepare()
    tr.FAMILY='local'
    tr.PLANS={k:dict(mode=k,lr=.000052,layers=3,loss=[2.,2.,1.08,4.85,.87,.69,1.44])for k in LOCAL}
    deps=tr.dependencies
    tr.dependencies=lambda:dict(deps(),**{n:sha(OUT/n)for n in ['local_axes.py','train_local.py']})
    tr.Bank=LocalData
    tr.compute=preserve
    tr.fit.__defaults__=(preserve,)
if __name__=='__main__':
    prepare()
    if sys.argv[1]=='smoke':
        tr.smoke()
        assert val('local_plan')['train']==val('wide_plan')['train']
    else:
        assert sys.argv[1]=='fit'
        tr.run()
