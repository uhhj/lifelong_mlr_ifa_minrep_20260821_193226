"""Enable a return to normal closing after correcting a displaced view. Frozen observations, no runtime timers."""
from policy41 import *
def restored(sp,seed,n=5000):
    a,v,x=first(sp);rng=np.random.default_rng(seed)
    live=a['mask']&(a['c']>=-12)&(a['c']<=3)&(x[:,11]>37)&(v[:,4]>.63)
    group=[]
    for dx,dy in [(-20.,8.),(19.,-5.)]:
        h=rng.choice(np.flatnonzero(live),n)
        z=x[h].copy()
        z[:,:6]+=rng.normal(size=(n,6))*[4,3,2,4,3,4]
        z[:,6:9]*=rng.uniform(.05,1.,(n,1))
        z[:,9:12]+=rng.normal(size=(n,1))*1.4
        z[:,12:15]+=rng.normal(size=(n,3))*[2,3,2]
        s=rng.normal(size=(n,2))*[4.,3.]+[dx,dy]
        group.append(available(z,s))
    return torch.from_numpy(np.vstack(group))
def normalset(sp):
    a,_,x=first(sp)
    mask=a['mask']&(a['c']>=-32)&(a['c']<=0)
    s=shift(x[a['j0']],data('origin')['beta'])[a['e']]
    ids=a['mask']&(a['c']>=-4)&(a['c']<=0)
    return torch.tensor(available(x[mask],s[mask])),torch.tensor(np.vstack([available(x[ids],np.tile(z,(ids.sum(),1))) for z in [[-21.,9.],[18.,-5.]]]))
def purchase(sp,seed,n=7000):
    a,_,x=first(sp);rng=np.random.default_rng(seed)
    ix=rng.choice(np.flatnonzero(a['mask']&(a['c']>=-9)&(a['c']<2)&(x[:,11]>40)),n)
    z=x[ix].copy()
    z[:,:6]+=rng.normal(size=(n,6))*[7,3,3,4,5,5]+[15,-3,-3,13,-5,-7]
    z[:,6:9]*=rng.uniform(.015,.55,(n,1))
    z[:,9:12]=rng.normal(size=(n,1))*1.3+55.
    dx=rng.uniform(-24,2,n)
    z[:,12:15]+=np.c_[dx,rng.uniform(6,31,n),dx+rng.normal(size=n)*3.]
    z[:,15:18]+=rng.normal(size=(n,3))*[.07,.046,1.9]
    return torch.from_numpy(available(z,rng.normal(size=(n,2))*[3.,3.]))
def adapt():
    train_x,train_y,train_w=dataset('train')
    xx,yy,ww=dataset('val')
    xextra=torch.cat([restored('train',4807),purchase('train',4808)])
    clean,shifted=normalset('val')
    rec=[]
    par=get('context_select')['best']['key']
    teacher=torch.jit.load(str(D/(par+'.pt'))).eval()
    with torch.no_grad():
        ref=teacher(train_x)
    for ix,alpha in enumerate([.9,2.1,4.]):
        torch.manual_seed(7988+ix)
        net=nn.Sequential(nn.Linear(xx.shape[1],64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,2))
        net.load_state_dict(torch.jit.load(str(D/(par+'.pt'))).state_dict())
        opt=torch.optim.AdamW(net.parameters(),lr=.0009)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,900,eta_min=.00006)
        for k in range(1,901):
            j=torch.randint(len(train_y),(448,));b=torch.randint(len(xextra),(64,))
            x=torch.cat([train_x[j],xextra[b]])
            y=torch.cat([train_y[j],torch.zeros(64,dtype=torch.long)])
            w=torch.cat([train_w[j],torch.full((64,),alpha)])
            out=net(x+.033*torch.randn_like(x))
            loss=(w*F.cross_entropy(out,y,weight=torch.tensor([2.,1.]),reduction='none')).mean()
            loss=loss+.03*F.smooth_l1_loss(out[:448],ref[j])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();sch.step()
            if k==1:
                assert torch.isfinite(loss)
                emit('smoke',ix,loss.item())
            if k%150==0:
                with torch.no_grad():
                    net.eval()
                    p=net(xx).argmax(1)
                    disturbance=p[yy==0].float().mean().item()
                    recall=p[yy==1].float().mean().item()
                    wrong=net(clean).argmax(1).sum().item()
                    corrected=net(shifted).argmax(1).sum().item()
                    score=1-recall+3*disturbance+.004*wrong+.00035*corrected
                    key='paired%d_%d'%(ix,k)
                    info=dict(key=key,parent=par,alpha=alpha,step=k,false=disturbance,recall=recall,affected=wrong,missed=corrected,score=score)
                    rec.append(info)
                    torch.jit.trace(net,clean[:5]).save(str(D/(key+'.pt')))
                    emit(key,round(score,5),wrong,corrected)
    rec.sort(key=lambda v:v['score'])
    save('paired_select',dict(best=rec[0],order=rec))
    emit('COMPLETE',rec[0])
if __name__=='__main__':adapt()
