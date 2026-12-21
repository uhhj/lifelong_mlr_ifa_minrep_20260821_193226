"""Train a small continuous correction for decelerating trajectories. No timer or activation rule."""
from calibrate35 import *
class Robust(nn.Module):
    def __init__(self,teacher,scale):
        super().__init__()
        self.teacher=teacher.eval()
        self.motion=nn.Linear(4,1,bias=False)
        nn.init.zeros_(self.motion.weight)
        self.register_buffer('normal',torch.tensor(float(scale)))
    def features(self,x,span):
        a=x[:,3:15].view(-1,4,3)
        energy=a.square().sum(2)
        rest=torch.exp(-energy.mean(1)/self.normal)
        end=torch.exp(-energy[:,2:].mean(1)/self.normal)
        return torch.stack([rest,rest*(span-115.)/28.,rest*torch.tanh((x[:,22]-9.)/4.),end-rest],1)
    def forward(self,x,span,origin):
        z=self.teacher(x,span,origin)
        return torch.cat([z[:,0:1]+self.motion(self.features(x,span)),z[:,1:]],1)
def design(a,teacher):
    active=a['hold']&a['mask'];pr=a['progress']
    positive=active&(a['rel']>=0)&(a['rel']<=2)
    negative=active&(a['rel']<=-5)&(pr<a['proxy'][:,4]-24)&(pr>0)
    rng=np.random.default_rng(539)
    x=[];t=[];y=[];att=[]
    for ids,sim,repeat in [(positive,'narrow',12),(negative,'narrow',3),(positive,'empty',4),(active,'real',1)]:
        r=np.flatnonzero(ids)
        for _ in range(repeat):
            sampled=a['features'][r].copy()
            length=pr[r].copy()
            if sim!='real':
                sampled[:,3:15]*=rng.choice([.0,.02,.04,.1,.15],(len(r),1))
                sampled[:,3:15]+=rng.normal(0,.085,(len(r),12))
                grip=rng.uniform(1.,5.,len(r))if sim=='empty'else rng.uniform(8.5,16.,len(r))
                sampled[:,15:23]=grip[:,None]+rng.normal(0,.12,(len(r),8))
                length+=rng.normal(0.,4.,len(r))
                sampled[:,1]+=rng.normal(0.,2.5,len(r))
            x.append(sampled);t.append(length)
            y.append((a['rel'][r]>=0)&(sim!='empty'))
            att.append(np.full(len(r),sim=='real'))
    x=torch.tensor(np.concatenate(x));t=torch.tensor(np.concatenate(t));y=torch.tensor(np.concatenate(y),dtype=torch.float32)
    valid=torch.tensor(np.concatenate(att))
    with torch.no_grad():z=teacher(x,t,x[:,22])[:,0]
    return x,t,y,valid,z
def fit(net,d,prior,reg):
    x,t,y,valid,z=d
    u=net.features(x,t).detach()
    opt=torch.optim.LBFGS(net.motion.parameters(),max_iter=80,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(set_to_none=True)
        margin=net.motion(u)[:,0]
        eye=z+margin
        # Cost-balanced paired examples plus retention on the original valid trajectories.
        loss=F.softplus(-eye[(y>0)&~valid]).mean()*prior+F.softplus(eye[(y==0)&~valid]).mean()
        loss+=F.binary_cross_entropy_with_logits(eye[valid],y[valid])+.20*margin[valid].square().mean()
        loss+=reg*net.motion.weight.square().mean()
        loss.backward()
        return loss
    before=float(closure().detach());opt.step(closure);after=float(closure().detach())
    assert 0.<after<=before and torch.isfinite(net.motion.weight).all()
    return before,after
def robustness(net,a):
    result=risk(net,a)
    short=miss=0;cases=0
    for shift in (-4.,0.,4.):
        for w in [9.,12.,15.]:
            x=a['features'].copy()
            x[:,15:23]=w;x[:,3:15]=0.
            s=output(net,a,x=x,pr=a['progress']+shift)[:,0]
            for v in phase_episodes(a['ep']):
                ids=v[a['hold'][v]&a['mask'][v]]
                end=ids[(a['rel'][ids]>=0)&(a['rel'][ids]<=2)]
                early=ids[(a['rel'][ids]<=-4)&(a['progress'][ids]<a['proxy'][ids,4]-24.)]
                if not len(end):continue
                short+=int((s[early]>0).any());miss+=int(not (s[end]>0).any());cases+=1
    result.update(uncertain=dict(n=cases,short=short,miss=miss),cost=nice(result['choice']+1.5*short+miss))
    return result
def main():
    init()
    assert not (D/'stable_lock.json').exists()
    t=chosen('pair')
    a=data('train');v=data('val');d=design(a,t)
    scores={'pair':robustness(t,v)};hist=[]
    actual=a['features'][a['hold']&(a['rel']==0)]
    speed=np.mean((actual[:,3:15].reshape(-1,4,3)**2).sum(2),axis=1)
    for k,(quantile,weight,reg) in enumerate([(.10,1.,.02),(.25,1.,.01),(.10,1.5,.01),(.25,2.,.008),(.4,1.5,.01)]):
        key='stable%d'%k
        net=Robust(t,np.quantile(speed,quantile))
        a0,a1=fit(net,d,weight,reg)
        f=D/(key+'.pt')
        torch.jit.script(net.eval()).save(str(f))
        s=robustness(torch.jit.load(str(f)).eval(),v)
        scores[key]=s
        hist.append(dict(k=key,sha=sha(f),prior=weight,reg=reg,quantile=quantile,loss=[a0,a1],params=4))
    order=sorted(scores,key=lambda k:(scores[k]['cost'],k))
    save('stable_board',dict(scores=scores,order=order,training=hist))
    for k in order:print(k,scores[k]['cost'],scores[k]['mae'],scores[k]['uncertain'],scores[k]['sensitivity'])
    sel=order[0]
    if sel!='pair':
        save('stable_lock',dict(model=sel,sha=sha(D/(sel+'.pt')),parent=read(D/'pair_lock.json')['sha'],validation=sha(D/'stable_board.json'),
          settings=read(D/'lock.json')['model'],utc=stamp(),uses='50 train, 8 validation; anchor-uncertainty analysis motivated by field replay'))
    print('PASS')
if __name__=='__main__':main()