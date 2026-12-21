"""Second, separately tracked robustness run. The held-out score of the original selection stays frozen.
Model fitting uses only the original training trajectories. Split validation chooses the step."""
from paired41 import *
def paired_examples(sp,seed,n):
    # Observations are near a seated approach, while the initial projection can come from
    # another camera bias. The artificial contact examples do not use field joint targets or images.
    rng=np.random.default_rng(seed)
    a,v,x=first(sp)
    ix=rng.choice(np.flatnonzero(a['mask']&(a['c']>=-8)&(a['c']<=0)&(x[:,11]>43)),n)
    z=x[ix].copy();u=rng.random(n)
    s=rng.normal(size=(n,2))*[4.4,4.6]+np.where(u[:,None]<.56,[-21.,8.],[19.,-6.])
    z[:,:6]+=rng.normal(size=(n,6))*[7.,4.,3.,5.,5.,5.]+[20,-5,-3,12,-4,-5]
    z[:,6:9]*=rng.uniform(.02,.7,(n,1))
    z[:,9:12]=rng.uniform(51.,60.,(n,1))+rng.normal(size=(n,3))*.52
    dx=rng.uniform(-23,-3,n);dy=rng.uniform(2,31,n)
    z[:,12:15]+=np.c_[dx,dy,dx]+rng.normal(size=(n,3))*[2,3.,3.]
    z[:,15:18]+=rng.normal(size=(n,3))*[.08,.06,1.65]
    return torch.from_numpy(available(z,s))
def prepare(sp,seed):
    x,y,w=dataset(sp)
    z=paired_examples(sp,seed,7500)
    clean=restored(sp,seed+1,1100)
    return x,y,w,z,clean
def fit():
    x,y,w,z,clean=prepare('train',9901)
    xx,yy,ww,zz,normal=prepare('val',3981)
    g,h=normalset('val')
    rec=[]
    par=get('paired_select')['best']['key']
    teacher=torch.jit.load(str(D/(par+'.pt'))).eval()
    with torch.no_grad():ref=teacher(x)
    for j,alpha in enumerate([.28,.7,1.75]):
        torch.manual_seed(26126+j)
        net=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,2))
        net.load_state_dict(teacher.state_dict())
        opt=torch.optim.AdamW(net.parameters(),lr=.0011)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1050,eta_min=.00008)
        for step in range(1,1051):
            a=torch.randint(len(x),(416,));b=torch.randint(len(z),(72,));c=torch.randint(len(clean),(24,))
            u=torch.cat([x[a],z[b],clean[c]])
            labs=torch.cat([y[a],torch.zeros(96,dtype=torch.long)])
            costs=torch.cat([w[a],torch.full((72,),alpha),torch.ones(24)])
            out=net(u+.033*torch.randn_like(u))
            loss=(costs*F.cross_entropy(out,labs,weight=torch.tensor([2.,1.]),reduction='none')).mean()
            loss=loss+.016*F.smooth_l1_loss(out[:416],ref[a])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step();sch.step()
            if step==1:
                assert torch.isfinite(loss)
                emit('smoke',j,loss.item())
            if step%175:continue
            with torch.no_grad():
                p=net(xx).argmax(1)
                false=float(p[yy==0].float().mean());recall=float(p[yy==1].float().mean())
                retained=float(1.-net(zz).argmax(1).float().mean())
                healthy=float(1.-net(normal).argmax(1).float().mean())
                wrong=int(net(g).argmax(1).sum());shifted=int(net(h).argmax(1).sum())
                score=(1.-recall)+false*3+(1.-retained)*.48+(1.-healthy)*.6+.004*wrong+.00035*shifted
                key='side%d_%d'%(j,step)
                rec.append(dict(key=key,parent=par,alpha=alpha,step=step,false=false,recall=recall,affected=wrong,missed=shifted,
                     offset_hold=retained,aligned=healthy,score=score))
                torch.jit.trace(net.eval(),g[:5]).save(str(D/(key+'.pt')))
                emit(key,round(score,5),round(recall,3),round(retained,3),wrong,shifted)
    rec.sort(key=lambda v:v['score'])
    save('side_select',dict(best=rec[0],order=rec))
    emit('COMPLETE',rec[0])
if __name__=='__main__':fit()
