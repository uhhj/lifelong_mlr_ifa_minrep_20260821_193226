"""Phase comparison: pair each terminal observation with earlier poses from its own successful pull."""
from paired_path import *
from path35 import nn,F,stage,nice
class PairTime(nn.Module):
    def __init__(self,teacher):
        super().__init__()
        self.teacher=teacher.eval()
        for param in self.teacher.parameters():param.requires_grad_(False)
        self.net=nn.Sequential(nn.Linear(10,20),nn.SiLU(),nn.Linear(20,1))
    def logits(self,x,span,score):
        speed=x[:,4:15:3]
        g=x[:,22]
        u=torch.stack([(span-125.)/22.,(x[:,1]-85.)/44.,speed[:,0]/12.,speed[:,1]/8.,
          speed[:,2]/6.,(g-12.)/6.,(g-x[:,15])/12.,torch.tanh(score/4.),
          torch.exp(-.5*(speed[:,0]/3.)**2),torch.exp(-.5*(speed[:,1]/2.)**2)],1)
        return self.net(u)[:,0]
    def forward(self,x,span,origin):
        z=self.teacher(x,span,origin)
        return torch.cat([self.logits(x,span,z[:,0])[:,None],z[:,1:]],1)
def pairs(a):
    rng=np.random.default_rng(160)
    good=a['hold']&a['mask']
    pr=a['progress'];r=a['rel'];f=a['features'];src=[]
    # Build counterfactual pairs by slowing the SAME endpoint/earlier histories.
    for v in phase_episodes(a['ep']):
        pos=v[good[v]&(r[v]>=0)&(r[v]<=2)]
        if not len(pos):continue
        base=a['proxy'][v[0],4]
        prior=v[good[v]&(r[v]<-2)&(pr[v]<base-10)&(pr[v]>base-64)]
        if len(prior)==0:continue
        for k in range(56):
            i=rng.choice(pos);j=rng.choice(prior)
            xp=f[i].copy();xn=f[j].copy()
            sense=rng.uniform(8.3,16.)
            if k%3!=0:xn[23:]=xp[23:]
            damp=rng.choice([0.,0.,.04,.2,.35,.5,.95])
            if k%2==0:xn[3:15]=xp[3:15]
            for x in (xp,xn):
                x[15:23]=sense+rng.normal(0,.1,8)
                x[3:15]*=damp
            early=rng.uniform(0.,1.)
            if early<.25:
                xn=xp.copy();xn[15:23]=rng.uniform(1.,5.)+rng.normal(0,.10,8);j=i
            src.append(np.stack([np.r_[xp,pr[i]],np.r_[xn,pr[j]]]))
    return stage(np.stack(src))
def train(name,neg,focus,teacher,a,seed=403):
    init(seed)
    net=PairTime(teacher).cuda()
    opt=torch.optim.AdamW(net.net.parameters(),lr=.006,weight_decay=.035)
    x=pairs(a);n=len(x)
    ids=a['hold']&a['mask']&(a['rel']<=2)
    z=stage(np.c_[a['features'][ids],a['progress'][ids]])
    y=stage((a['rel'][ids]>=0).astype('f'))
    importance=stage(np.where(a['rel'][ids]>=0,2.,np.where(a['rel'][ids]>=-6,1.,.10)))
    with torch.no_grad():
        u=teacher(z[:,:131],z[:,131],z[:,22])[:,0]
        row=x.flatten(0,1)
        r=teacher(row[:,:131],row[:,131],row[:,22])[:,0].reshape(n,2)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,950,eta_min=.0001)
    l=[]
    for t in range(950):
        pair=torch.randint(0,n,(240,),device='cuda');batch=torch.randint(len(z),(320,),device='cuda')
        b=x[pair].flatten(0,1).clone()
        b[:,1]+=torch.randn_like(b[:,1])*4.
        b[:,3:15]+=torch.randn_like(b[:,3:15])*.19
        q=r[pair].flatten().clone()
        # Keep the cue imperfect on both sides of the pair.
        q=q+torch.randn_like(q)*1.3
        q=torch.where(torch.rand_like(q)<.40,q.view(-1,2)[:,0].repeat_interleave(2),q)
        p,s=net.logits(b,b[:,131]+torch.randn_like(q)*1.7,q).reshape(-1,2).unbind(1)
        a0=z[batch]
        obs=net.logits(a0,a0[:,131],u[batch])
        ord_loss=F.softplus(2.-p+s).mean()
        ref=F.binary_cross_entropy_with_logits(obs,y[batch],weight=importance[batch])
        loss=(F.softplus(-p)+neg*F.softplus(s)).mean()/(1.+neg)+.34*ord_loss+focus*ref
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
        l.append(loss.detach())
    assert torch.isfinite(torch.stack(l)).all()
    net=net.eval().cpu()
    path=D/(name+'.pt')
    torch.jit.script(net).save(str(path))
    v=dict(k=name,step=950,neg=neg,focus=focus,early_pair_count=n,seed=seed,sha=sha(path),loss=float(torch.stack(l[-100:]).mean()))
    print(name,v['loss'],flush=True)
    return v
def risk(net,val):
    z=stress_score(net,val)
    # In addition to temporal error, penalize early release on a slow prefix, even within the last 24 mm.
    risk=[]
    for speed in (.15,.30,.50):
        f=val['features'].copy();f[:,3:15]*=speed;f[:,15:23]=10.
        s=output(net,val,x=f)[:,0]
        for v in phase_episodes(val['ep']):
            w=v[val['hold'][v]]
            go=w[s[w]>0]
            if len(go):risk.append(max(0.,val['proxy'][w[0],4]-val['progress'][go[0]]))
            else:risk.append(20.)
    z['slow_remaining_mean']=nice(np.mean(risk));z['slow_remaining_p90']=nice(np.percentile(risk,90))
    z['choice']=nice(z['robust_metric']+z['slow_remaining_mean']+z['slow_remaining_p90'])
    return z
def main():
    init()
    assert not (D/'pair_lock.json').exists()
    a=data('train');v=data('val');k=[]
    for i,(neg,focus)in enumerate([(1.,1.),(1.5,2.),(2.,3.),(3.,3.),(4.,2.),(2.,6.)]):
        if '--resume-scoring' in sys.argv:
            name='cal%d'%i
            line,=[s for s in (D/'cal2.log').read_text().splitlines() if s.startswith(name+' ')]
            k.append(dict(k=name,step=950,neg=neg,focus=focus,early_pair_count=len(pairs(a)),seed=403,
                sha=sha(D/(name+'.pt')),loss=float(line.split()[1])))
        else:k.append(train('cal%d'%i,neg,focus,chosen(),a))
    z={p['k']:risk(torch.jit.load(str(D/(p['k']+'.pt')),map_location='cpu').eval(),v)for p in k}
    order=sorted(z,key=lambda i:(z[i]['choice'],i))
    for n in order:
        print(n,z[n]['choice'],z[n]['mae'],z[n]['sensitivity'],z[n]['slow_remaining_p90'])
    save('pair_board',dict(order=order,train=k,scores=z))
    w=order[0]
    save('pair_lock',dict(model=w,sha=sha(D/(w+'.pt')),parent=read(D/'path_lock.json')['sha'],validation=sha(D/'pair_board.json'),
       settings=read(D/'lock.json')['model'],utc=stamp(),uses='50 train, 8 val; development based on earlier replay, no field or test optimization data'))
    print('PASS')
if __name__=='__main__':main()