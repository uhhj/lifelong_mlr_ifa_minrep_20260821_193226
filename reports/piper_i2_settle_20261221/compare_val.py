"""Compare causal transition adapters using only the original validation split."""
from third import Third,score
from stress_seq import *
from ar_fit import opener
from sequence_fit import signs
class Autoregressive(Third):
    extra=4
    def __init__(self,head=False):
        super().__init__(head)
        self.o=opener().cuda()
    def forward(self,x,f,t,mem,flags,geo):
        h=signs(mem,t,flags)
        z,v,_=self.m(geo,semantics(x),h[:,:8])
        p=z.softmax(1)
        rec=self.o(geo,h,torch.cat([p,flags[:,2:]],1)).softmax(1)
        p=p*(1.-rec[:,1:3].sum(1,keepdim=True))+torch.cat([torch.zeros_like(p[:,:3]),rec[:,1:3]],1)
        w=(p[:,EMPTY]+rec[:,2]).square()*flags[:,0]
        if self.enhanced:route,raw=self.a(x,f,t,mem,w,rec[:,3:]*flags[:,0:1])
        else:route,raw=self.a(x,f,t,mem,w)
        st,mode,out=self.r(x,f,t,mem,route,raw)
        flags2=torch.maximum(flags[:,:2],torch.stack([(st[:,0]==0).float(),(st[:,0]==1).float()],1))
        next_state=torch.cat([flags2,rec[:,1:]],1)
        return st,mode,out,next_state,p,v,w
def policy(name):
    assert name in ('variable','again','carry','again_carry')
    return (Autoregressive if 'carry'in name else Third)(name.startswith('again')).eval()
def select():
    assert not (D/'selection.json').exists()
    out=[]
    for name in ('variable','again','carry','again_carry'):
        a=read(D/(name+'_chrono_val.json'))
        rows=[r for grp in ('regular','vary')for r in read(D/(name+'_'+grp+'_checks_val.json'))]
        assert a['approach_equal']
        changed=a['changes']
        error=sum(not r['clean'] for r in rows)
        early=sum(r['early']for r in rows)
        cube=sum(r['cube']for r in rows)
        # Lexicographic comparison with no field or test examples and no runtime thresholds.
        rank=[changed,error,early+cube,a['phase_diff'],int(name.startswith('again')),int('carry'in name)]
        out.append(dict(name=name,n=len(rows),rank=rank))
    pick=min(out,key=lambda v:v['rank'])
    h=read(D/'motion_pick.json')
    files=[h['name']+'_best.pt','conditioned.pt','sequence.pt','opening.pt','dual.pt','again.pt','autoregressive.pt']
    sources=['phase_run.py','third.py','compare_val.py','sight.py','bridge.py','reopen.py','sequence_fit.py','ar_fit.py']
    result=dict(choices=out,pick=pick,motion=h,immutable=audit(),selection_split='val',
         frozen={k:sha(D/k) for k in files+sources},
         decision_order=['natural commands changed','imperfect synthetic sequences','early close or cube counts',
                'changed internal roles','extra role context','uses recurrent component'],
         time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    save('selection.json',result);log('chosen',pick)
def selected():
    item=read(D/'selection.json')
    assert all(sha(D/k)==v for k,v in item['frozen'].items())
    assert item['immutable']==audit()
    return policy(item['pick']['name'])
if __name__=='__main__':
    seed();audit()
    for name in sys.argv[1:]:
        if name=='select':select()
        else:score('val',policy(name),name)
    log('PASS')
