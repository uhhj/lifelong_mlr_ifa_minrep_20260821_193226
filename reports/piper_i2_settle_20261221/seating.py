"""Offline three-stage candidate with learned recovery state. No timers or condition on the commands."""
from ease_fit import *
from sense import sense
from sequence_fit import signs
from third import score
from torch import nn
class Seating(nn.Module):
    extra=1
    def __init__(self):
        super().__init__()
        base=calibrated()
        self.m=base.m;self.o=base.o;self.r=base.r
        self.s=sense().cuda()
        assert sha(D/'role.pt')==read(D/'role_fit.json')['traced']
        self.a=torch.jit.load(str(D/'role.pt'),map_location='cuda').eval()
    def forward(self,x,f,t,mem,flags,geo):
        h=signs(mem,t,flags)
        z,v,_=self.m(geo,semantics(x),h[:,:8])
        base=z.softmax(1)
        rec=self.o(geo,h,base).softmax(1)
        p=base*(1.-rec[:,1:3].sum(1,keepdim=True))+torch.cat([torch.zeros_like(base[:,:3]),rec[:,1:3]],1)
        signal=x[:,-56:].view(-1,8,7)[:,:,6]*1.e3
        prev=mem[:,0]*.5
        confidence=self.s(signal,prev,flags[:,1]).softmax(1)
        normal,slip,secure=confidence.unbind(1)
        # Posterior redistribution acts on proposed motions, never on position feedback.
        take=secure*p[:,EMPTY]
        mix=p*(1.-slip[:,None])
        zero=torch.zeros_like(take)
        mix=mix+torch.stack([zero,take,zero,slip-take,zero],1)
        w=((p[:,EMPTY]+rec[:,2])*normal+slip).square()*flags[:,0]
        remember=self.s.track(flags[:,2],confidence,prev,flags[:,1])
        route,raw=self.a(x,f,t,mem,w,flags[:,2].square()*flags[:,0])
        st,mode,out=self.r(x,f,t,mem,route,raw)
        marks=torch.maximum(flags[:,:2],torch.stack([(st[:,0]==0).float(),(st[:,0]==1).float()],1))
        next_state=torch.cat([marks,remember[:,None]],1)
        return st,mode,out,next_state,mix,v,w
def evaluate():
    seed(4756);audit()
    m=Seating().eval()
    score('val',m,'seating')
    score('test',m,'seating')
    out=[]
    for i in range(5):
        b=field(i);r=one(i,b,m,'seat_')
        out.append(r);save('seat_fixed.json',out)
        z=decisions(i,'seat_')['model']
        assert torch.isfinite(z['prob']).all() and float(z['prob'].amin())>-.00001
        assert (z['prob'].sum(1)-1.).abs().max()<1.e-5
        s=r['summary']['contact']
        log(i,s['stat']['closing']['mean'],s['decisions'][:15],s.get('open_loss'),s.get('last8'))
    log('PASS')
if __name__=='__main__':evaluate()
