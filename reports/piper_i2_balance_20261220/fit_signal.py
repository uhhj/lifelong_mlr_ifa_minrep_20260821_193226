"""Vary relative feature amplitude and the marginal lag target in matched experiments."""
from fit_equilibrium import *
from amplitude import embed
class Amp(Geometry):
    def augment(self):
        super().augment()
        self.depart=torch.tanh(-self.speed[:,1]/4.5)
        self.height_term=(self.bump*self.depart)
        self.advance=.6*self.advanced+.4*self.bias
        # Relative to the recorded range of elevations across original held successes.
        z=self.axis[:,2]
        self.late_term=(torch.tanh((z-self.axis[self.realheld,2].mean())/17.)*
                        torch.tanh((self.axis[:,1]-self.axis[self.realheld,1].mean())/32.))
def strength(head,b,ids,times,cfg):
    saved=b.smooth
    # Learn the onset at the previously observed rate of travel.
    b.smooth=saved+cfg['lead']*b.height_term+cfg['onset']*b.depart*b.advance-cfg['lagheight']*b.late_term
    v=equilibrium_loss(head,b,ids,times,cfg)
    b.smooth=saved
    return v
def test(mode,**updates):
    d=dict(mix=.64,var=.15,penalty=.48,lead=0.,onset=0.,lagheight=0.)
    return design3(mode,**dict(d,**updates))
ALT={
  'signal':test('sense5'),
  'forcefree':test('sense8'),
  'current':test('sense10',lead=.33,onset=.36,lagheight=.23),
  'wider':test('wide7',lead=.27,onset=.5,lagheight=.27,mix=.75,penalty=.6),
  'driftless':test('joint7',lead=.38,onset=.42,lagheight=.3,mix=.55,penalty=.62,restore=1.15),
  'offset':test('local7',lead=.55,onset=.34,lagheight=.33,mix=.64,var=.25,penalty=.51,restore=1.3)}
SIGDEPS=EQDEPS+['amplitude.py','fit_signal.py']
if __name__=='__main__':train('signal_fit',ALT,Amp,strength,SIGDEPS)
