"""Arm-head training on the extended distribution. All weights start at Rail12."""
import train_rail as tr
from objective import *
import railset
from wide_bank import full_bank,full_z,MORE

# Soft costs on training examples. No online branching or changes to command mapping.
class Wide(Bank):
    def target(self):
        super().target()
        x,y,z=self.loc.T
        w=np.degrees(self.q[:,5])
        m=self.held
        self.strata=gpu(np.stack([m,m&(x>228),m&(x<188),m&(z<10),m&(z>30),
                 m&(w<-62),m&(w<-75),m&(w<-62)&(x>228),m&(w<-62)&(z<10),
                 self.empty,self.empty&(x>228),self.empty&(w<-62)],1)).float()
        self.extra=gpu(numpy(self.b['variant'])>=10)
        self.risk=gpu((1.+np.maximum(-w-55.,0.)/43.+np.abs(x-215.)/73.)).float()
        self.risk=self.risk.clamp(max=2.8)
    def draws(self,steps):
        # Same 576 observations + 96 rollouts, include first-observation pairs
        # when the latest sample is observable by the motion branch.
        age=self.age
        self.age=np.maximum(age,2)
        ids=super().draws(steps)
        self.age=age
        return ids

def wide_loss(net,b,ids,times,cfg):
    empty,level,simulation,retain,branch,vertical,weight=cfg
    base,terms=compute(net,b,ids,times,cfg[:5])
    mu,_,l=net.forward_fn(b.z[ids])
    v=modal(mu,l)[:,:6]*b.u
    q=b.pose[ids]
    inc=xyz(q+v)-xyz(q)
    held=b.stage[ids]==PULL
    miss=b.stage[ids]==FREE
    goal=b.want[ids,:3]
    x,y,z=inc.unbind(1)
    # Keep local pull distance and attitude without learning to chase
    # a height reference. Estimate average drift in several pose strata.
    loss_y=3.45*h((y-goal[:,1])*1.45)+1.83*h(F.relu(y-.94*goal[:,1])*2.)
    residual=.85*h(z*2.1)+.66*h(x*1.65)+vertical*h(F.relu(z)*2.1)
    neutral=h(inc*2.3).sum(1)+.27*abs(inc).sum(1)+.14*h(v*227.).mean(1)
    risk=b.risk[ids]
    group=b.strata[ids]
    avg=group.T@inc/group.sum(0).clamp(min=1.)[:,None]
    balance=(.42*h(avg[:,0]*2.)+.72*h(avg[:,2]*2.4)).mean()
    old=base+((loss_y+residual*risk)*held+weight*neutral*miss*risk).mean()
    val=old+balance
    return val,torch.cat([val.detach()[None],terms[1:]])

CONFIG={
    'spread':('recent',2.9e-5,[1.8,1.87,1.03,4.2,.84,.38,1.12]),
    'stretch':('last',2.9e-5,[1.8,1.87,1.03,4.2,.84,.38,1.12]),
    'plane':('recent',3.8e-5,[2.1,2.16,1.52,4.6,.95,2.8,1.58]),
    'level':('last',3.8e-5,[2.1,2.16,1.52,4.6,.95,2.8,1.58])
}
def prepare():
    tr.FAMILY='wide'
    tr.PLANS={k:dict(mode=m,lr=lr,layers=3,loss=c)for k,(m,lr,c)in CONFIG.items()}
    deps=tr.dependencies
    tr.dependencies=lambda:dict(deps(),**{n:sha(OUT/n)for n in ['fine_input.py','recent_input.py','wide_bank.py','train_wide.py','wide.json']})
    railset.load_bank=full_bank
    railset.cache_z=full_z
    tr.Bank=Wide
    tr.compute=wide_loss
    tr.fit.__defaults__=(wide_loss,)
    assert val('wide')['station_ok']
def main():
    prepare()
    if sys.argv[1]=='smoke':tr.smoke()
    else:
        assert sys.argv[1]=='fit'
        tr.run()
if __name__=='__main__':main()
