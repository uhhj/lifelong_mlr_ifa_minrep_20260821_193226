"""Post-audit phase disambiguation. Retrain only a state feature using paired training inputs.
The first selection and test audit remain separate. No runtime rules on any class.
"""
from sequence_fit import Sequence,cache,opener,met
from third import Third,score
from compare_val import selected
from stress_seq import *
class Distinct(nn.Module):
    def __init__(self):
        super().__init__()
        self.old=opener()
        self.cue=nn.Sequential(nn.Linear(4,16,bias=False),nn.SiLU(),nn.Linear(16,5,bias=False))
        nn.init.zeros_(self.cue[2].weight)
    def forward(self,g,h,p):
        # Existing history feature of the motion head, not a new actuator condition.
        base=self.old(g,h,p)
        u=h[:,7:8]
        feat=torch.cat((u,u*p[:,2:3],u*h[:,1:2],u*torch.tanh(g[:,40:41])),1)
        return base+self.cue(feat)
def forward(m,x):
    return m(x[:,:65],x[:,65:84],x[:,84:])
def later(x,gen):
    p=x.clone()
    p[:,65+7]=1.
    p[:,65+1]=torch.rand(len(p),generator=gen)
    p[:,33:41]-=torch.rand(len(p),1,generator=gen)*.3
    p[:,84:89]=p[:,84:89]*torch.rand((len(p),1),generator=gen)
    p[:,86]+=1.-p[:,84:89].sum(1)
    return p
def fit():
    seed(711,False);audit()
    assert read(D/'selection.json')['pick']['name']=='variable'
    m=Distinct()
    gen=torch.Generator().manual_seed(711)
    x,y,g=cache('train')
    v,t,q=cache('val')
    vv=later(v,gen)
    opt=torch.optim.AdamW(m.cue.parameters(),lr=.056,weight_decay=.002)
    best=None
    for step in range(1,325):
        ix=torch.randint(len(x),(256,),generator=gen)
        seen=later(x[ix],gen)
        opt.zero_grad(set_to_none=True)
        logits=forward(m,seen)
        d=logits[:,1:].logsumexp(1)-logits[:,0]
        loss=F.softplus(d+6.).mean()+.23*F.softplus(d.max()+4.)
        loss.backward()
        assert torch.isfinite(loss)
        opt.step()
        if step%27==0:
            with torch.no_grad():
                b=forward(m,vv).softmax(1)
                a=forward(m,v);before=forward(m.old,v)
                assert torch.equal(a[v[:,72]==0.],before[v[:,72]==0.])
                peak=float(1.-b[:,0].min())
                cost=peak*100.+.003*sum(float(p.norm())for p in m.cue.parameters())
                if best is None or cost<best['cost']:
                    best=dict(step=step,cost=met(cost),peak=met(peak),paired=len(b),changed=int((a.argmax(1)!=before.argmax(1)).sum()))
                    params=copy.deepcopy(m.cue.state_dict())
    assert all(p.grad is None for p in m.old.parameters())
    h=pack('distinct.pt',dict(params=params,seed=711,step=best['step'],origin=sha(D/'selection.json')))
    save('distinct_fit.json',dict(best=best,sha=h,seed=711,steps=324,batch=256,train_only=True))
    log('PASS fit',best)
class Revised(Third):
    def __init__(self):
        super().__init__(False)
        path=D/'distinct.pt'
        ck=load(path)
        assert sha(path)==read(D/'distinct_fit.json')['sha'] and ck['origin']==sha(D/'selection.json')
        self.o=Distinct()
        self.o.cue.load_state_dict(ck['params'])
        self.o.cuda().requires_grad_(False).eval()
if __name__=='__main__':
    fit();m=Revised().eval()
    score('val',m,'distinct')
    save('revision.json',dict(prior=sha(D/'selection.json'),extra=sha(D/'distinct.pt'),
             note='Revision after observing test interference. Repeat audit, not a new blind test.'))
    score('test',m,'distinct')
    log('PASS')
