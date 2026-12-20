"""Fit the natural response where training evidence is consistent. Use aligned as the sole anchor."""
from fit_center import *
from signals import sense
features_fit.condition=sense
class Core(Center):
    def augment(self):
        super().augment()
        u=self.inertial[7]
        v=self.inertial[13]
        slow=self.inertial[22]
        # Regression supervision only. Larger positive response examples get
        # extra weight to correct downward force direction without imposing
        # a bias up on every frame. The online encoding never uses this fit.
        self.stable=.7*u+.3*v
        self.ampl=(.13**2+self.stable.square()).sqrt()-.13
        self.reliable=1.+(u-v).abs()
        self.fastest=self.stable+.2*(u-slow)
        self.middle=float(self.ampl[self.realheld].mean())
        self.base_depth=gpu(self.loc[:,1]).float()
        slow_end=(.5*self.slow[:,1]+.5*self.speed[:,1])
        self.progress=torch.tanh(slow_end/7.)
def lift(head,b,ids,times,params):
    base,ts=after_loss(head,b,ids,times,params)
    m,_,l=Chart(head,b,ids).forward_fn(b.z[ids])
    u=modal(m,l)[:,:6]*b.u
    q=b.pose[ids]
    d=xyz(q+u)-xyz(q)
    dv=d-b.old[ids]
    # Preserve direction and speed on the original pose. For transformed
    # poses teach the same response curve with their own physical geometry.
    z=b.stable[ids]
    target=params['linear']*z+params['tail']*b.ampl[ids]-params['bias']*b.middle
    goal=target+params['original']*b.old[ids,2]
    e=d[:,2]-goal
    hold=b.grip[ids]
    free=b.lossflag[ids]
    k=h(dv[:,0]*2.8)+.69*h(dv[:,1]*2.56)
    v=h(e*4.9)+.32*e.square()
    high=(1.+params['hard']*b.ampl[ids])
    err=params['vertical_gain']*v*high+params['retain_xy']*k
    def meanmask(x,mask):return (x*mask).sum()/mask.float().sum().clamp(min=1.)
    # Differentiate both axial directions in neutral supervision. Balance
    # the signed offset also over moving trajectories.
    dy=d[:,1]
    ctl=meanmask(dy,free)
    dx=meanmask(d[:,0],free)
    main=meanmask(e,hold)
    prior=meanmask(dv[:,0],hold)
    neutral=(h(d*3.7).sum(1)+.5*dy.square()+.87*h(F.relu(dy)*3.5))
    drift=(h(ctl*6.8)+.55*h(dx*5.6))*params['neutral_gain']+h(main*5.)+.73*h(prior*4.6)
    total=base+(err*hold+params['align']*free*neutral).mean()+drift*.62
    return total,torch.cat([total.detach()[None],ts[1:],drift.detach()[None]])
def plan2(mode,**kw):
    args=dict(empty=4.8,modes=1.35,lr=4.3e-5,seq=.085,cmd=.16,x=.1,asym=.1,
        vertical=0.,orig=1.,zloss=.1,priorx=2.3,keep=6.5,retain=2.15,push=1.64,side=1.23,
        linear=1.26,tail=1.8,bias=1.42,original=.68,hard=2.25,vertical_gain=6.3,retain_xy=6.7,
        neutral_gain=1.78,align=1.55)
    return plan(mode,**dict(args,**kw))
RPLANS={'apex':plan2('ridge'),'pulse':plan2('phasefree',linear=1.37,tail=2.12,bias=1.78),
 'smooth':plan2('smooth',linear=1.06,tail=1.66,bias=1.4,vertical_gain=4.85,original=.56),
 'persist':plan2('trend',linear=1.23,tail=2.28,bias=1.63,original=.85,neutral_gain=3.55),
 'flow':plan2('locality',linear=1.24,tail=1.68,bias=1.23,retain_xy=8.95),
 'span':plan2('span',linear=1.35,tail=1.92,bias=1.46,vertical_gain=9.,hard=2.96,keep=7.5)}
RDEPS=DEPS+['signals.py','fit_ridge.py']
if __name__=='__main__':train('ridge_fit',RPLANS,Core,lift,RDEPS)
