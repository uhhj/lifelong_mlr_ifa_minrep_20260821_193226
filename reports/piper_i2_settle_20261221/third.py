"""Offline inference path for a recovery-conditioned contact bridge."""
from sequence_fit import opener,signs
from stress_seq import *
class Third(Triplet):
    def __init__(self,head=True):
        super().__init__()
        self.o=opener().cuda()
        self.enhanced=head
        name='again' if head else 'dual'
        assert sha(D/(name+'.pt'))==read(D/(name+'_fit.json'))['traced']
        self.a=torch.jit.load(str(D/(name+'.pt')),map_location='cuda').eval()
    def forward(self,x,f,t,mem,flags,geo):
        h=signs(mem,t,flags)
        z,v,_=self.m(geo,semantics(x),h[:,:8])
        p=z.softmax(1)
        rec=self.o(geo,h,p).softmax(1)
        p=p*(1.-rec[:,1:3].sum(1,keepdim=True))+torch.cat([torch.zeros_like(p[:,:3]),rec[:,1:3]],1)
        w=(p[:,EMPTY]+rec[:,2]).square()*flags[:,0]
        tag=rec[:,3:]*flags[:,0:1]
        if self.enhanced:route,raw=self.a(x,f,t,mem,w,tag)
        else:route,raw=self.a(x,f,t,mem,w)
        st,mode,out=self.r(x,f,t,mem,route,raw)
        flags2=torch.maximum(flags,torch.stack([(st[:,0]==0).float(),(st[:,0]==1).float()],1))
        return st,mode,out,flags2,p,v,w
def score(sp,model,tag):
    a,z=demo_scores(sp,model)
    save(tag+'_chrono_'+sp+'.json',a)
    log('natural',tag,a['changes'],a['phase_diff'],a['peak_retry'],a['unchanged'])
    for alt in [False,True]:
        name=tag+('_vary'if alt else '_regular')
        z=report_seq(sp,model,name,alt)
        d=bank(sp,alt)
        detail=read(D/(name+'_'+sp+'.json'))['detail']
        for i,r in enumerate(detail):
            h=arr(z['code'][d['d']['ep']==i])
            r['cube']=bool((h==1).any())
            r['excess']=int((h==1).sum())
            r['clean']=bool(r['opened'] and r['stopped'] and not r['early'] and r['reclose']and not r['further_open']and not r['cube'])
        save(name+'_checks_'+sp+'.json',detail)
        log(name,len(detail),'clean',sum(r['clean']for r in detail),'cube',sum(r['cube']for r in detail))
if __name__=='__main__':
    seed(77);audit()
    for name in sys.argv[1:]:score('val',Third(name=='again').eval(),name)
