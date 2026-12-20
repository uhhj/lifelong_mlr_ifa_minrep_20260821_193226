"""Supervise both moving and settling states. Only training examples provide gradients.
This is a contrast of motion-history features, not command-side compensation.
"""
from fit_scale import *
from kinetic_input import raw as derivatives,embed
features_fit.condition=embed
class Inertial(Damped):
    def augment(self):
        super().augment()
        h=numpy(self.b['h'])
        self.dy=gpu(np.vstack([derivatives(h[j:j+12000].astype(float))for j in range(0,len(h),12000)])).float()
def compare_motion(head,b,ids,times,cfg):
    primary,terms=strength(head,b,ids,times,cfg)
    j=ids[-110:]
    m,_,l=Chart(head,b,j).forward_fn(b.z[j])
    q=b.pose[j]
    v=xyz(q+modal(m,l)[:,:6]*b.u)-xyz(q)
    k=b.dy[j]
    rate=k[:,2]+k[:,3]
    label=cfg['alpha']*rate+cfg['beta']*k[:,3]-cfg['third']*torch.tanh(k[:,2]/2.2)**3
    target=1.36*torch.tanh(label/1.36)
    e=v[:,1]-target
    error=h(e*5.)+.38*e.square()
    xx=xyz(q[:,None,:]+m[:,:,:6]*b.u)-xyz(q[:,None])
    sep=h((xx[:,:,1]-target[:,None])*3.4)
    mixture=(sep*(.6*(l.detach()/1.65).softmax(1)+.4/l.shape[1])).sum(1)
    aux=((error+.47*mixture)*b.lossflag[j]).mean()
    total=primary+cfg['inertia']*aux
    return total,torch.cat([total.detach()[None],terms[1:],aux.detach()[None]])
def combined(mode,**kw):
    d=dict(restore=1.18,lagheight=.35,still=1.8,tails=.65,push=.86,push_center=1.2,penalty=.42,
           alpha=.22,beta=.64,third=0.,inertia=1.95)
    return setup(mode,**dict(d,**kw))
KPLANS={
 'residual':combined('speed4',alpha=.23,beta=.78),
 'kinetic':combined('speed7',alpha=.28,beta=1.09),
 'brake':combined('speed7',alpha=.02,beta=.38,third=.86,inertia=2.25),
 'returnless':combined('speed10',alpha=.32,beta=1.5,third=.18,inertia=2.28),
 'settling':combined('joint5',alpha=.18,beta=.72,third=.54),
 'coasting':combined('joint9',alpha=.11,beta=.5,third=1.1,inertia=2.55),
 'adaptive':combined('space6',alpha=.14,beta=.56,third=.72,inertia=2.25),
 'quiescent':combined('speed4',alpha=.01,beta=.21,third=1.17,inertia=2.53)}
KDP=SDP+['kinetic_input.py','fit_kinetic.py']
if __name__=='__main__':train('kinetic_fit',KPLANS,Inertial,compare_motion,KDP)
