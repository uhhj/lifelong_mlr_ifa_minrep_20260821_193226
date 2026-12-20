"""Feature-only ablation with learned feedback from the last recovery state."""
from sequence_fit import cache,met
from stress_seq import *
class Sequence(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc=nn.Sequential(nn.Linear(65+19+5+4,112),nn.SiLU(),nn.Linear(112,80),nn.SiLU(),nn.Linear(80,5))
    def forward(self,g,con,p):
        return self.fc(torch.asinh(torch.cat([g,con,p],1)))
def forward(m,x):
    return m(x[:,:65],x[:,65:84],x[:,84:])
@torch.no_grad()
def grade(m,val):
    m.eval();x,y,g=val
    p=forward(m,x).softmax(1)
    hit=p.argmax(1)==y
    values=[]
    for i in range(6):
        sel=g==i
        values.append([int(sel.sum()),int((~hit&sel).sum()),met((1-p[sel,y[sel]]).mean())])
    danger=float(1.-p[g==0,0].amin())
    failure=met(p[(g>=2),0].mean())
    score=met(2.*danger+5.*failure+sum(j[2] for j in values))
    return dict(sets=values,natural_peak=met(danger),failure=failure,cost=score)
def causal(sp):
    x,y,g=cache(sp)
    # Synthetic windows end with at least six neutral inputs. A series never starts mid-return.
    assert y[-1]==0
    h=F.one_hot(y.roll(1),5)[:,1:].float()
    return torch.cat([x,h],1),y,g
def run(smoke=False):
    seed(4252,False);audit()
    x,y,g=causal('train')
    v=causal('val')
    m=Sequence()
    w=torch.zeros(len(y))
    for i,r in enumerate([.34,.10,.13,.16,.145,.125]):w[g==i]=r/(g==i).sum()
    H=12 if smoke else 1620
    idx=torch.multinomial(w,H*256,replacement=True).reshape(H,-1)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.008)
    sc=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0031,total_steps=H,pct_start=.12,final_div_factor=25.)
    best=None
    for step,j in enumerate(idx,1):
        m.train();opt.zero_grad(set_to_none=True)
        z=x[j].clone()
        z[:,:33]+=torch.randn_like(z[:,:33])*.12
        z[:,33:65]+=torch.randn_like(z[:,33:65])*.019
        z[:,65:84]+=torch.randn_like(z[:,65:84])*.011
        z[:,84:89]+=torch.randn_like(z[:,84:89])*.08
        z[:,89:]*=(.70+.30*torch.rand(len(j),1))
        z[:,89:]+=torch.randn_like(z[:,89:])*.025
        z[torch.rand(len(j))<.08,89:]=0.
        logits=forward(m,z)
        loss=F.cross_entropy(logits,y[j],reduction='none')
        margin=logits[:,1:].logsumexp(1)-logits[:,0]
        confidence=F.softplus(2.-margin*torch.where(y[j]==0,-1.,1.))
        value=loss.mean()+.21*confidence.mean()+.06*confidence.topk(12).values.mean()
        value.backward()
        nn.utils.clip_grad_norm_(m.parameters(),4.,error_if_nonfinite=True)
        opt.step();sc.step()
        if step%81==0 or step==H:
            score=grade(m,v)
            if best is None or score['cost']<best['val']['cost']:
                best=dict(step=step,loss=met(value),val=score)
                params=copy.deepcopy(m.state_dict())
    res=dict(groups=torch.bincount(g),best=best,total=H,batch=256,seed=4252)
    if not smoke:
        res['sha']=pack('autoregressive.pt',dict(params=params,step=best['step'],parent=read(D/'motion_pick.json')['sha']))
        save('ar_fit.json',res)
    log('PASS',res)
def opener():
    p=D/'autoregressive.pt'
    assert sha(p)==read(D/'ar_fit.json')['sha']
    ck=load(p)
    assert ck['parent']==read(D/'motion_pick.json')['sha']
    m=Sequence();m.load_state_dict(ck['params'])
    return m.requires_grad_(False).eval()
if __name__=='__main__':
    run(True);run(False)
