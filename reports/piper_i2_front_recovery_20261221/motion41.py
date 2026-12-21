"""Motion distillation with high, displaced and partly occluded contacts. Labels use the training fold only."""
from fit41 import *
from track41 import prior
def extra(sp,seed,n):
    a,v,x=first(sp)
    ref=data('tracking')['ref']
    A=data('projection')['A']
    rng=np.random.default_rng(seed)
    # Near a transition, learners see both open and empty finger histories at the same pose.
    ok=(a['c']>=-12)&(a['c']<1)&a['mask']&(v[:,4]>.63)&(x[:,11]>41)
    i=rng.choice(np.flatnonzero(ok),n)
    d=x[i].copy()
    rand=lambda a,b:rng.uniform(a,b,n)
    off=rng.normal(size=(n,6))*[9,12,6,7,6,7]+[6,9,14,15,-6,4]
    off[:,2]=rand(4,32)
    d[:,:6]+=off
    d[:,6:9]*=rand(.04,.7)[:,None]
    d[:,6:9]+=rng.normal(size=(n,3))*1.1
    dx=rand(-34,-6)
    sy=rand(7,30)
    d[:,12:15]+=off@A+np.c_[dx,sy,dx]+rng.normal(size=(n,3))*[3,3,3]
    d[:,16:18]+=rng.normal(size=(n,2))*[.16,4.]
    e=d[:,12:15]-ref[None,12:15]
    out=np.empty((n,6),'f')
    out[:,0]=-.113*e[:,1]-.013*off[:,0]
    out[:,1]=-.066*e[:,0]-.039*e[:,2]-.014*off[:,1]
    out[:,2]=.38-.035*off[:,2]
    out[:,3:]=-.048*off[:,3:6]
    # Preserve projected progress at a slower speed and clear a partial close.
    fields=[];goal=[]
    for m in range(3):
        z=d.copy()
        z[:,9:12]=rand(50,60)[:,None]+rng.normal(size=(n,3))*.6
        y=out.copy()
        if m:
            z[:,9:12]=rng.uniform(5,55,(n,3)) if m==1 else rand(6,53)[:,None]+rng.normal(size=(n,3))*1.6
            z[:,16]-=rand(.0,.19)
            y[:,2]+=1.48*(55.-z[:,11])/50
            y[:,1]-=.67*(55.-z[:,11])/50
        fields.append(servo(z));goal.append(4.4*np.tanh(y/4.4))
    return torch.from_numpy(np.vstack(fields)),torch.from_numpy(np.vstack(goal))
def benchmark(net,xx,yy,vx,vy,vu):
    with torch.no_grad():
        score=net(xx)[:,2:]
        err=float((score-yy).abs().mean())
        change=float((score.reshape(3,-1,6)[:,:,:2].std(0)).mean())
        raw=net(vx[vy==1])[:,2:]
        yr=vu[vy==1]
        mae=float((raw-yr).abs().mean())
        m=yr[:,2]>1.0
        risk=float((raw[m,2]<0.).float().mean())
    return dict(lateral=err,inconsistent=change,arm=mae,down=risk,score=err+.4*change+2.2*mae+5.*risk)
def fit():
    x,y,u,_=arrays('train');x=x[y==1];u=u[y==1]
    vx,vy,vu,_=arrays('val')
    ex,ey=extra('train',4894,6400);xx,yy=extra('val',4393,1900)
    p=get('front_select')['best']['key']
    teacher=torch.jit.load(str(D/(p+'.pt'))).eval()
    rec=[]
    base=benchmark(teacher,xx,yy,vx,vy,vu)
    for h,w in enumerate((.32,.84,1.8)):
        torch.manual_seed(7847+h)
        model=Delta(ex.shape[1],64)
        model.load_state_dict(teacher.state_dict())
        opt=torch.optim.AdamW(model.parameters(),lr=.0012)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1050,eta_min=.00006)
        for s in range(1,1051):
            a=torch.randint(len(x),(320,));b=torch.randint(len(ex),(240,))
            inp=torch.cat([x[a],ex[b]])
            goal=torch.cat([u[a],ey[b]])
            pred=model(inp+.033*torch.randn_like(inp))[:,2:]
            losses=F.smooth_l1_loss(pred,goal,reduction='none',beta=.35)
            loss=((losses[:320].mean(0)+w*losses[320:].mean(0))*torch.tensor([1.2,1.,1.65,.46,.38,.39])).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();sch.step()
            if s==1:
                assert torch.isfinite(loss)
                emit('smoke',h,float(loss.detach()))
            if not s%210:
                m=benchmark(model,xx,yy,vx,vy,vu)
                k='motion%d_%d'%(h,s)
                torch.jit.trace(model.eval(),ex[:4]).save(str(D/(k+'.pt')))
                rec.append(dict(key=k,parent=p,cost=w,step=s,**m))
                emit(k,round(m['score'],4),round(m['arm'],3),round(m['lateral'],3))
    rec.sort(key=lambda z:z['score'])
    save('motion_select',dict(best=rec[0],parent=base,order=rec))
    emit('COMPLETE',base,rec[0])
if __name__=='__main__':fit()
