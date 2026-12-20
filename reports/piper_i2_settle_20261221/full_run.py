"""Causal learned recovery context for the frozen gripper head and the motion mixture."""
from reopen import opener,signs
from stress_seq import *
class Full(Triplet):
    def __init__(self,second=False):
        super().__init__()
        self.o=opener().cuda()
        if second:
            assert sha(D/'dual.pt')==read(D/'dual_fit.json')['traced']
            self.a=torch.jit.load(str(D/'dual.pt'),map_location='cuda').eval()
    def forward(self,x,f,t,mem,flags,geo):
        h=signs(mem,t,flags)
        z,v,_=self.m(geo,semantics(x),h[:,:8])
        p=z.softmax(1)
        rec=self.o(geo,h,p).softmax(1)
        p=p*rec[:,:1]+torch.cat([torch.zeros_like(p[:,:3]),rec[:,1:]],1)
        w=(p[:,EMPTY]+rec[:,2]).square()*flags[:,0]
        route,raw=self.a(x,f,t,mem,w)
        st,mode,out=self.r(x,f,t,mem,route,raw)
        flags2=torch.maximum(flags,torch.stack([(st[:,0]==0).float(),(st[:,0]==1).float()],1))
        return st,mode,out,flags2,p,v,w
if __name__=='__main__':
    seed();audit()
    model=Full('dual'in sys.argv).eval()
    for sp in sys.argv[2:]:
        if sp=='dual':continue
        s,z=demo_scores(sp,model)
        save(sys.argv[1]+'_chrono_'+sp+'.json',s)
        log('natural',sp,s['changes'],s['peak_retry'],s['unchanged'])
        z=report_seq(sp,model,sys.argv[1])
        if sp=='val':log(torch.cat([z['weight'][:16,None],z['code'][:16,None],z['raw'][:16]],1).numpy().round(2))
    log('PASS')
