"""Drift-centered targets with high-fidelity distillation of the pulled posture."""
from fit_disturbed import *
from coordinates import encode,VAR
import features_fit
features_fit.condition=encode
class Center(Disturbed):
    def augment(self):
        super().augment()
        t=result('training_response')
        # Estimate a smooth mean correction for the well-sampled part of the pull.
        # The mean is removed over that interval to avoid adding a vertical bias.
        z=t['kernel']['7']
        dep=np.array(z['depth']);bias=np.array(z['fit'])
        sub=t['summary']
        well=np.array([s[2]for s in sub])>10
        lower=min(v[0] for v,m in zip(sub,well)if m)
        upper=max(v[1] for v,m in zip(sub,well)if m)
        self.center=float(bias[(dep>=lower)&(dep<upper)].mean())
        self.direction=self.inertial[7]-self.center
        self.low_arm=gpu(self.allfree&(self.ty==POST))
    def select_input(self,mode):
        if getattr(self,'current_mode',None)==mode:return
        self.input_cache={}
        super().select_input(mode)
        self.current_mode=mode
def center_loss(head,b,ids,times,cfg):
    base,terms=after_loss(head,b,ids,times,cfg)
    m,_,l=Chart(head,b,ids).forward_fn(b.z[ids])
    mode=modal(m,l)[:,:6]*b.u
    q=b.pose[ids]
    vel=xyz(q+mode)-xyz(q)
    held=b.grip[ids]
    lost=b.lossflag[ids]
    # Keep horizontal and angular velocity close to aligned on held examples.
    goal=b.old[ids]
    x,y,z=vel.unbind(1)
    target=cfg['factor']*b.direction[ids]+cfg['prior']*goal[:,2]
    dz=z-target
    d=vel-goal
    offset=h(d[:,0]*3.2)+.68*h(d[:,1]*2.4)
    hdev=(h((mode-b.before[ids])*300.).mean(1))
    keep=h(dz*3.8)+.19*dz.square()
    # Make width-conditioned horizontal drift costly on both sides of zero.
    # Particular emphasis on the middle and end of the transition.
    idle=(.87*x.square()+.58*y.square()+.38*z.square()+.52*h(x*2.9)+.85*h(y*3.25))
    static=(held*(cfg['travel']*offset+cfg['tilt']*keep+cfg['angle']*hdev)+lost*cfg['idle']*idle).mean()
    # Center the signed drift of the held and misses directly.
    def bias(d,mask):return h((d*mask).sum()/mask.float().sum().clamp(min=1.)*3.5)
    group=bias(dz,held)+.75*bias(d[:,0],held)+.92*bias(y,lost)+.65*bias(x,lost)
    val0=base+static+cfg['balance']*group
    return val0,torch.cat([val0.detach()[None],terms[1:],static.detach()[None]])
def specific(feature,**changes):
    options=dict(empty=4.46,modes=1.38,lr=4.1e-5,seq=.15,asym=.24,x=.19,cmd=.18,
         retain=2.1,vertical=0.,orig=1.,zloss=.35,priorx=1.3,keep=6.3,side=1.4,push=1.,
         idle=2.15,travel=6.35,tilt=7.2,angle=1.2,factor=1.6,prior=.80,balance=.44)
    return plan(feature,**dict(options,**changes))
CPLANS={'center':specific('range'),
        'adapt':specific('precise',tilt=9.45,factor=1.98),
        'sense':specific('sensor',factor=1.37,prior=.54,balance=.67),
        'pace':specific('state',factor=1.93,tilt=8.3,angle=.7,seq=.08),
        'slope':specific('detail',factor=1.47,prior=1.,empty=5.23),
        'stable':specific('coarse',factor=1.,prior=1.,travel=8.9,retain=3.33)}
DEPS=ADDITIONAL+['coordinates.py','fit_center.py']
if __name__=='__main__':train('centered_fit',CPLANS,Center,center_loss,DEPS)
