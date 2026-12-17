"""Train only the I2 jaw readout on cached, frozen E15 inputs."""
import math
from head import *
def source(sp):
    d=details(sp)
    normal=load(JAW/f'{sp}_private.pt')[0]['full']
    ids,x=load(ROOT/(sp+'_stale.pt'))
    assert np.array_equal(ids.numpy(),np.flatnonzero(d['dt']<18))
    return d,normal.cuda(),ids.numpy(),x.cuda()
def dataset(d,ids):
    cols=[]
    def add(index,prior,weight,group):
        a=index.copy()
        orig=np.r_[np.arange(len(d['j'])),ids][a]
        goal=d['goal'][orig]
        y=np.where((goal==2)==(prior==2),1,np.where(goal==2,2,0))
        cols.append(np.stack([a,prior,y,weight*d['ok'][orig],np.full(len(a),group)],1))
    idx=np.arange(len(d['j']))
    dt=d['dt'];goal=d['goal'];last=d['last']
    # Real previous command or a correct hold. Emphasize transitions and
    # adjacent hard negatives on both sides.
    add(idx,last,np.where(last!=goal,10,np.where((dt<14)|(d['next_d']<=14),3,1)),0)
    # Missed close / erroneous opening. Missed release / erroneous close.
    wrong=np.where(goal!=2,2,np.where(dt<80,d['prior'],0))
    wrong[(wrong==2)&(goal==2)]=0
    assert np.all((wrong==2)!=(goal==2))
    add(idx,wrong,np.where(dt<12,3,.55),1)
    opened=idx[goal==2]
    add(opened,1-wrong[opened],np.full(len(opened),.45),2)
    # Same post-switch observations with stale width, paired for a missed
    # command (repeat the intended change) and a command already sent (hold).
    assert np.all(d['prior'][ids]!=goal[ids])
    for k,prior in enumerate([d['prior'][ids],goal[ids]]):
        add(ids*0+len(idx)+np.arange(len(ids)),prior,np.where(dt[ids]<8,3,1.),3+k)
    return np.concatenate(cols)
def main():
    setup();verify()
    assert not (ROOT/'recovery.pt').exists()
    d,x,ids,stale_x=source('train')
    val,v,vi,vf=source('val')
    mu=x[d['ok']].mean(0);sd=x[d['ok']].std(0).clamp_min(.001)
    a=(torch.cat([x,stale_x])-mu)/sd
    assert torch.isfinite(a).all() and not a.requires_grad
    m=dataset(d,ids);m=m[m[:,3]>0]
    assert set(m[:,2])=={0,1,2}
    ix,pr,y=torch.tensor(m[:,0:3].T,dtype=torch.long,device='cuda')
    epochs=30;steps=81;batch=256;seed=1815
    sam=torch.multinomial(torch.tensor(m[:,3]),epochs*steps*batch,True,
            generator=torch.Generator().manual_seed(seed)).reshape(epochs,steps,batch)
    optmodel=Recovery(a.size(1)).cuda()
    opt=torch.optim.AdamW(optmodel.parameters())
    probe=np.concatenate([np.flatnonzero(m[:,2]==c)[:12] for c in range(3)])
    loss=F.cross_entropy(optmodel(a[ix[probe]],pr[probe]),y[probe]);loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all()for p in optmodel.parameters())
    opt.step()
    draws=m[sam.numpy().ravel()]
    protocol=dict(seed=seed,epochs=epochs,steps=steps,batch=batch,smoke=float(loss.detach()),
        classes=['close','hold','open'],draws=np.bincount(draws[:,2].astype(int)).tolist(),
        groups=np.bincount(draws[:,4].astype(int)).tolist(),
        stale_actions=np.bincount(draws[draws[:,4]==3,2].astype(int),minlength=3).tolist(),
        index_sha=hashlib.sha256(sam.numpy().tobytes()).hexdigest())
    print(protocol)
    torch.manual_seed(seed)
    model=Recovery(a.size(1)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*steps,eta_min=.00003)
    best=-1;curve=[]
    for epoch,batches in enumerate(sam.cuda(),1):
        model.train();losses=[]
        for h in batches:
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(a[ix[h]],pr[h]),y[h])
            loss.backward();opt.step();sched.step()
            losses.append(loss.detach())
        model.eval()
        head=(model,mu,sd)
        row=evaluate_head(branches(head,v),val,vi,branches(head,vf))
        row.update(epoch=epoch,loss=float(torch.stack(losses).mean()))
        assert np.isfinite(row['loss'])
        curve.append(row)
        if row['score']>best:
            best=row['score'];pick=row
            torch.save(dict(weights=model.state_dict(),base=PIN,epoch=epoch,mu=mu,sd=sd,protocol=protocol),ROOT/'recovery.pt')
        if epoch%5==0:print(epoch,row['score'],pick['epoch'])
    assert sha(CP)==PIN
    save('selection.json',dict(base=PIN,sha256=sha(ROOT/'recovery.pt'),protocol=protocol,
         splits=read(ROOT/'prepared.json'),params=sum(p.numel()for p in model.parameters()),best=pick,curve=curve))
    h=locked_head()
    assert evaluate_head(branches(h,v),val,vi,branches(h,vf))['score']==best
    print('selected',pick)
if __name__=='__main__':main()
