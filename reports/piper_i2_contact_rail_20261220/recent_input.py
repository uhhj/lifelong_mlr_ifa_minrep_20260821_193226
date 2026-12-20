"""Compare causal scaling of the last available aperture and its history.

All frames are from the original past window. No substituted action, actuator
state, model switch or threshold at inference. Only the motion branch sees
the added continuous coordinate. A23 uses the original tokens.
"""
from fine_input import *
RECENT={'recent':(4.,1.30,6.,1.),'last':(6.,1.29,8.,1.),
        'past':(6.,1.29,8.,0.),'context':(5.,1.28,8.,.68)}
def signal(w,spec,scale):
    gain,r,p,mix=spec
    # The most recent scalar can be used because the policy makes a single
    # prediction at the end of the observed eight-frame window.
    e=torch.exp(-(w/(r*scale)).pow(p))
    return w*.001-gain*(mix*e[:,-1:]+(1.-mix)*e)
class Recent(Fine):
    def tokens(self,q,vis,spec):
        v=signal(q[:,:,6],spec,self.scale)
        return Encode.tokens(self,torch.cat([q[:,:,:6],v[:,:,None]*1000.],-1),vis,MODES['original'])
@torch.inference_mode()
def run():
    prep()
    net=model()
    enc=Recent(net)
    initial.MODES.update(RECENT)
    for sp in ('val','train'):build(enc,sp,RECENT)
    scores=evidence(RECENT)
    assert clean()
    save('recent_encoding',dict(parameters=RECENT,opening=enc.scale,probe=scores,
        data={sp:{n:val(sp+'_z_'+n)for n in RECENT}for sp in ['train','val']},
        source=sha(Path(__file__)),station_ok=clean()))
    print('PASS',flush=True)
if __name__=='__main__':run()
