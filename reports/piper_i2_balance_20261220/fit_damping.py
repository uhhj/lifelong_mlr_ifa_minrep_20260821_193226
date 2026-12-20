"""Compare smooth velocity-dependent training labels against nominal neutral labels.
No velocity is tested, exchanged or limited at execution. All use the same prediction code.
"""
from fit_signal import *
class Damped(Amp):
    def augment(self):
        super().augment()
        vel=(self.speed[:,1]/4.7+self.slow[:,1]/11.)*.5
        # Train with both the linear and the higher-order sensitivity of the axial motion.
        self.vel1=vel.tanh()
        self.vel3=self.vel1**3
        self.vel5=self.vel1**5
def damping(head,b,ids,times,cfg):
    primary,terms=strength(head,b,ids,times,cfg)
    j=ids[-110:]
    m,_,l=Chart(head,b,j).forward_fn(b.z[j])
    q=b.pose[j]
    x=xyz(q[:,None]+m[:,:,:6]*b.u)-xyz(q[:,None])
    v=xyz(q+modal(m,l)[:,:6]*b.u)-xyz(q)
    y=-(b.vel1[j]*cfg['linear']+b.vel3[j]*cfg['cubic']+b.vel5[j]*cfg['fifth'])
    e=v[:,1]-y
    w=(l.detach()/1.65).softmax(1)
    centers=(x[:,:,1]-y[:,None])
    stable=h(6.*e)+.6*e.square()+.12*h(x[:,:,0]*2.3).mean(1)
    aux=(h(centers*4.3)*(.6*w+.4/w.shape[1])).sum(1)
    more=(stable+.55*aux)*b.lossflag[j]
    total=primary+cfg['strength']*more.mean()
    return total,torch.cat([total.detach()[None],terms[1:],more.detach().mean()[None]])
def option4(mode,**updates):
    opt=dict(still=2.3,tails=.62,push=1.04,push_center=1.45,linear=.21,cubic=.55,fifth=0.,strength=1.8,
             lagheight=.24,lead=.24,onset=.22,mix=.69,penalty=.56)
    return test(mode,**dict(opt,**updates))
DAMP={
  'biasless':option4('spatial',linear=.11,cubic=.74),
  'resist':option4('sense5',linear=.27,cubic=.72,lagheight=.18,lead=.25),
  'calm':option4('sense8',linear=.46,cubic=.35,lagheight=.28,lead=.31,onset=.41),
  'cubic':option4('sense8',linear=.05,cubic=1.06,lagheight=.42,lead=.12,restore=1.05),
  'quintic':option4('wide7',linear=.12,cubic=.12,fifth=1.21,lagheight=.38,lead=.58,onset=.35),
  'stationary':option4('sense10',linear=.55,cubic=.56,lagheight=.33,onset=.66,strength=2.25,lead=.38)}
DDEP=SIGDEPS+['fit_damping.py']
if __name__=='__main__':train('damping_fit',DAMP,Damped,damping,DDEP)
