"""Offline three-stage candidate with learned recovery state. No timers or condition on the commands."""
from ease_fit import *
from sense2 import sense
from sequence_fit import signs
from third import score
from torch import nn
class Held(nn.Module):
    extra=1
    def __init__(self):
        super().__init__()
        base=calibrated()
        self.m=base.m;self.o=base.o;self.r=base.r
        self.s=sense().cuda()
        self.load_context('held')
    def load_context(self,name):
        path=D/(name+'.pt')
        assert sha(path)==read(D/(name+'_fit.json'))['traced']
        self.context_file=path.name
        self.a=torch.jit.load(str(path),map_location='cuda').eval()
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
        mix=p*(1.-slip[:,None])+torch.stack([slip*0.,slip*0.,slip*0.,slip,slip*0.],1)
        w=((p[:,EMPTY]+rec[:,2])*normal+slip).square()*flags[:,0]
        remember=self.s.track(flags[:,2],confidence,prev,flags[:,1])
        holding=(1.-prev)*(mix[:,0]+mix[:,4])*(1.-w)*flags[:,0]
        route,raw=self.a(x,f,t,mem,w,flags[:,2].square()*flags[:,0],holding)
        st,mode,out=self.r(x,f,t,mem,route,raw)
        marks=torch.maximum(flags[:,:2],torch.stack([(st[:,0]==0).float(),(st[:,0]==1).float()],1))
        next_state=torch.cat([marks,remember[:,None]],1)
        return st,mode,out,next_state,mix,v,w
def evaluate():
    seed(4756);audit()
    m=Held().eval()
    score('val',m,'held')
    score('test',m,'held')
    out=[]
    for i in range(5):
        b=field(i);r=one(i,b,m,'held_')
        out.append(r);save('held_fixed.json',out)
        z=decisions(i,'held_')['model']
        assert torch.isfinite(z['prob']).all() and float(z['prob'].amin())>-.00001
        assert (z['prob'].sum(1)-1.).abs().max()<1.e-5
        s=r['summary']['contact']
        log(i,s['stat']['closing']['mean'],s['decisions'][:15],s.get('open_loss'),s.get('last8'))
    log('PASS')
if __name__=='__main__':evaluate()
