"""Refine release intent by paired unfinished pulls. Keep the selected disengagement module fixed."""
from assess import *
from second import revised
from torch import nn
class Evidence(nn.Module):
    def __init__(self,ref,k):
        super().__init__()
        self.fixed=ref.requires_grad_(False).eval()
        self.tower=nn.Sequential(nn.Linear(10,32),nn.SiLU(),nn.Linear(32,24),nn.SiLU(),nn.Linear(24,1))
        self.k=k
    def forward(self,x,span,origin):
        u=self.fixed(x,span,origin)
        d=x[:,4:15:3]
        w=x[:,22];y=x[:,1]
        state=torch.stack([(span-120.)/25.,(y-90.)/36.,d[:,0]/14.,d[:,1]/8.,d[:,2]/4.,d[:,3]/3.,
            (d[:,0]-d[:,1]*2.)/9.,(w-12.)/6.,(w-x[:,15])/12.,(w-x[:,20])/7.],1)
        # An additive learned score, not a release veto or minimum distance.
        v=self.tower(state)[:,0]+self.k*torch.tanh(u[:,0]/3.)
        return torch.cat([v[:,None],u[:,1:]],1)
def complete(a,scale):
    mix=revised(a,2,594)['intent']
    rng=np.random.default_rng(1041)
    r=a['rel'];p=a['progress'];mask=a['hold']&a['mask']
    early=mask&(r<=-6)&(a['proxy'][:,4]-p>=22)&(p>=15)
    positive=mask&(r>=0)&(r<=2)
    rows=[mix]
    for k in range(10):
        # Use a completed image with the earlier pose of the same trajectory, or the real earlier image.
        parts=(k%2==0)
        ix=np.flatnonzero(early if parts else positive)
        n=len(ix);c=a['features'][ix].copy();pr=p[ix].copy()
        if parts:
            swap=np.searchsorted(a['idx'],a['idx'][ix]-r[ix])
            if k%4==0:c[:,23:]=a['features'][swap,23:]
            short=np.ones(n,dtype=bool)
        else:
            short=rng.uniform(size=n)<.49
            for j in np.flatnonzero(short):
                cand=np.flatnonzero(early & (a['ep']==a['ep'][ix[j]]))
                if len(cand):
                    donor=rng.choice(cand[-10:])
                    c[j,:3]=a['features'][donor,:3];pr[j]=p[donor]
                else:short[j]=False
        damp=rng.choice([0.,0.,.04,.22,.5,.84],size=(n,1))
        c[:,3:15]*=damp
        w=rng.uniform(8.1,15.8,(n,1))
        c[:,15:23]=w+rng.normal(0,.15,(n,8))
        weight=np.where(short,.22*scale if parts else .73*scale,1.)
        rows.append(np.c_[c,pr,w,~short,weight])
    return stage(np.concatenate(rows))
def fit(key,k,s):
    init(52)
    ref=readnet(read(D/'lock.json')['selected'])
    net=Evidence(ref,k).cuda()
    u=complete(data('train'),s)
    params=net.tower.parameters();opt=torch.optim.AdamW(params,lr=.003,weight_decay=.025)
    it=1200;sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,it,eta_min=.00025)
    probs=u[:,-1]
    inds=torch.multinomial(probs,it*320,replacement=True).view(it,320)
    ck=[];ls=[]
    for t in range(1,it+1):
        a=u[inds[t-1]]
        v=a[:,:131].clone()
        v[:,3:15]+=torch.randn_like(v[:,3:15])*.25
        v[:,15:23]+=torch.randn_like(v[:,15:23])*.11
        v[:,1]+=torch.randn_like(v[:,1])*3.0
        z=net(v,a[:,131]+torch.randn_like(a[:,131])*1.8,a[:,132])
        loss=F.binary_cross_entropy_with_logits(z[:,0],a[:,-2])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
        ls.append(loss.detach())
        if t in (400,800,1200):
            assert torch.isfinite(torch.stack(ls)).all()
            n=f'{key}_{t:04d}'
            p=D/(n+'.pt')
            child=copy.deepcopy(net).cpu().eval()
            torch.jit.script(child).save(str(p))
            stat=dict(key=n,step=t,sha=sha(p),initial=float(torch.stack(ls[:25]).mean()),loss=float(torch.stack(ls[-100:]).mean()))
            print(n,stat['loss'],flush=True)
            ck.append(stat)
    return dict(contrast=s,cue=k,seed=52,n=len(u),steps=ck,trainable=sum(p.numel()for p in net.tower.parameters()))
def stress_score(net,a):
    r=criteria(net,a);x=a['features'];p=a['progress'];ii=a['hold']&a['mask'];rel=a['rel']
    pres=[]
    for w in [9.,13.]:
        for motion in [0.,.25,.55]:
            u=x.copy();u[:,3:15]*=motion;u[:,15:23]=w
            z=output(net,a,u)[:,0]
            shifted=u.copy()
            near=np.flatnonzero(ii&(rel<=-2))
            terminal=np.searchsorted(a['idx'],a['idx'][near]-rel[near])
            shifted[near,23:]=x[terminal,23:]
            compare=output(net,a,shifted)[:,0]
            for g in phase_episodes(a['ep']):
                use=g[ii[g]]
                last=a['proxy'][g[0],4]
                incomplete=use[(p[use]<last-24.)&(rel[use]<-3)]
                first=use[z[use]>0]
                still=use[(rel[use]>=0)&(rel[use]<=2)]
                pres.append([int((z[incomplete]>0).any()),int((compare[incomplete]>0).any()),int(not(z[still]>0).any()),
                           max(0.,last-p[first[0]])if len(first)else 0.])
    t=np.asarray(pres)
    r['sensitivity']=dict(n=len(t),early=int(sum(t[:,0])),visual_trap=int(sum(t[:,1])),miss=int(sum(t[:,2])),
                          avg_early=nice(t[:,3].mean()),p90_early=nice(np.percentile(t[:,3],90)))
    r['robust_metric']=nice(r['score']+np.dot(t[:,:3].sum(0),[1.,1.,2.])+.65*t[:,3].mean())
    return r
def main():
    assert not (D/'path_lock.json').exists()
    init()
    v=data('val')
    results={};hist=[]
    for j,(q,k) in enumerate([(1.,0.),(1.,1.),(1.,2.),(2.,1.),(2.,2.),(2.,3.)]):
        h=fit(f'pull{j}',float(k),q)
        hist.append(h)
        for c in h['steps']:
            m=torch.jit.load(str(D/(c['key']+'.pt')),map_location='cpu').eval()
            stats=stress_score(m,v)
            results[c['key']]=stats
    order=sorted(results,key=lambda k:(results[k]['robust_metric'],k))
    save('path_scores',dict(order=order,board=results,training=hist))
    name=order[0]
    info=dict(model=name,sha=sha(D/(name+'.pt')),parent=read(D/'lock.json')['export'],validation=sha(D/'path_scores.json'),
       settings=read(D/'lock.json')['model'],utc=stamp(),uses='50 train, 8 val only; corrective round motivated by field replay')
    save('path_lock',info)
    for k in order[:7]:
        v=results[k]
        print(k,v['robust_metric'],v['mae'],[z['f']for z in v['rows']],v['sensitivity'])
    print('PASS',stamp())
if __name__=='__main__':main()