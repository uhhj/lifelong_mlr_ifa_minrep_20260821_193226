"""Supervision from the demonstration height distribution and training-only latent swaps.
The center line, confidence, and perturbations appear in the loss only.
"""
from fit_decay import *
class Geometry(Easing):
    def augment(self):
        super().augment()
        a=self.loc[self.held&self.standard]
        # Only the training bank is used to form loss targets. Val has no gradient updates.
        y=np.arange(30.,271.,5.)
        profile=np.array([np.median(a[abs(a[:,1]-r)<9.,2])if np.sum(abs(a[:,1]-r)<9.)>=12 else np.nan for r in y])
        good=np.isfinite(profile)
        x=self.loc[:,1]
        c=np.interp(x,y[good],profile[good])
        dev=(c-self.loc[:,2])/9.
        # Prior extrema translate to highest confidence in a small correction
        # near the support of observed trajectories; confidence decays away from them.
        self.bump=gpu(dev*np.exp(-.5*dev**2)).float()
        self.bias=self.inertial[7]
        self.advanced=gpu(np.interp(x+numpy(self.speed[:,1])*.86,
                     result('training_response')['kernel']['7']['depth'],result('training_response')['kernel']['7']['fit'])).float()
        self.smooth=self.bump*(.38+.8*torch.tanh(1.62*(self.advanced+.24*self.bias)))
        self.mean_z=gpu(numpy(self.teacher_z[self.natural]).mean(0))
def equilibrium_loss(head,b,ids,times,cfg):
    original=b.direction
    b.direction=cfg['dep']*original+cfg['restore']*b.smooth+cfg['pullback']*b.bump
    b.direction=b.direction+cfg['forward']*(b.advanced-b.bias)
    loss,terms=drift_loss(head,b,ids,times,cfg)
    b.direction=original
    # Change only the feature source of already-sampled hypothetical empty contexts.
    # Prevent the image latent from forcing a nonzero translation when its texture,
    # phase or posture is unfamiliar. Test, evaluation, and object outcomes are unused.
    j=ids[-110:]
    base=b.teacher_z[j]
    p=b.teacher_z[ids[:110]]
    alternate=b.z[j]+cfg['mix']*(p-base)+cfg['var']*(base-b.mean_z[None])
    q=b.pose[j]
    m,_,l=Chart(head,b,j).forward_fn(alternate)
    vel=xyz(q[:,None,:]+m[:,:,:6]*b.u)-xyz(q)[:,None]
    a=h(vel*2.3).sum(2)+.083*vel.square().sum(2)
    focus=(.85*l.detach()).softmax(1)
    cost=.5*(a*focus).sum(1)+.36*a.mean(1)+.14*a.amax(1)
    aux=(cost*b.lossflag[j]).mean()
    loss=loss+cfg['penalty']*aux
    return loss,torch.cat([loss.detach()[None],terms[1:],aux.detach()[None]])
def design3(mode,**kw):
    d=dict(scaled=1.13,center=1.21,depth_cost=11.1,pooled=1.,dep=.06,lag=.0,coast=0.,
           still=3.4,tails=.8,restore=.66,pullback=.16,forward=.18,mix=.41,var=.15,penalty=.31)
    return transport(mode,**dict(d,**kw))
EQ={
   'equity':design3('localpose',restore=.91,pullback=.24),
   'equilibrium':design3('spatial',mix=.64,var=.15,penalty=.48),
   'depthwise':design3('localpose',restore=1.22,pullback=.12,forward=.36,mix=.75,var=.24,penalty=.41),
   'near':design3('jointpose',surface='hybrid',scaled=1.32,center=1.38,dep=.13,restore=1.05,
                    forward=.16,mix=.55,var=.31,penalty=.53),
   'relief':design3('moment',scaled=1.25,center=1.24,restore=1.4,pullback=.12,plane=7.5,mix=.62,penalty=.7),
   'neutralize':design3('localpose',restore=.77,pullback=.21,dep=.05,forward=.25,penalty=.51,mix=.85,var=.3)}
EQDEPS=ADEPS+['fit_equilibrium.py']
if __name__=='__main__':train('equilibrium_fit',EQ,Geometry,equilibrium_loss,EQDEPS)
