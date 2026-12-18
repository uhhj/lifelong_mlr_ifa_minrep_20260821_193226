"""Continue epoch 14 with hard-negative sampling and sequence losses."""
from chain_utils import *
import copy
def mine(d,prob):
    rank=prob[:,2,0]
    region=np.zeros(len(rank),int)
    for k,e,_ in d['es']:
        r=d['j'][k]
        region[k[(r>=e[0]-75)&(r<e[0])]]=1
        for h in [1,3]:
            region[k[(r>=e[h]+1)&(r<min(e[h]+60,e[h+1]))]]=h//2+2
    region[(~d['ok'])|(d['goal']!=2)|(d['last']!=2)]=0
    hard=np.zeros(len(rank),bool)
    counts=[]
    for h in [1,2,3]:
        v=np.flatnonzero(region==h)
        top=v[np.argsort(-rank[v],kind='stable')[:max(1,len(v)//4)]]
        hard[top]=True
        counts.append([len(v),len(top)])
    return region,hard,counts
def spans(d,n):
    ok=[]
    for k,e,_ in d['es']:
        z=np.lib.stride_tricks.sliding_window_view(k,n)
        mask=d['ok'][z].all(1)&(np.diff(d['j'][z],axis=1)==1).all(1)
        ok.append(z[mask])
    return np.concatenate(ok)
def sequence_loss(model,x,seq,goal,last):
    # Complete 8-frame contiguous clips. Compare probability of keeping
    # the intended target and a reversal after a correct transition.
    z=x[seq];B,T,D=z.shape
    prev=last[seq];g=goal[seq]
    logits=model(z.reshape(-1,D),prev.reshape(-1)).view(B,T,3)
    p=logits.softmax(-1)
    want=torch.where((g==2)==(prev==2),1,torch.where(g==2,2,0))
    ce=F.cross_entropy(logits.flatten(0,1),want.flatten(),reduction='none').view(B,T)
    # Probability of an erroneous next target, conditioning on demonstrator history.
    opened=torch.where(prev==2,1-p[:,:,0],p[:,:,2])
    err=torch.where(g==2,1-opened,opened)
    same=g[:,1:]==g[:,:-1]
    # Penalize gratuitous flips in constant stretches and immediately after correct edges.
    flip=opened[:,1:]*(1-opened[:,:-1])+opened[:,:-1]*(1-opened[:,1:])
    edge=(g[:,:-1]!=prev[:,:-1])
    return .35*ce.mean()+.7*err.amax(1).mean()+.8*(flip*same*(1+2*edge.float())).mean()
def train():
    setup();audit()
    path=HERE_SEQ/'chain.pt'
    assert not path.exists()
    d,x,ids,fx=source('train')
    val,v,vi,vf=source('val')
    parent=locked_head();init,mu,sd=parent
    original=score_chain(branches(parent,v),val,vi,branches(parent,vf))
    print('baseline',original)
    region,hard,counts=mine(d,branches(parent,x))
    seq=spans(d,8)
    m=dataset(d,ids);m=m[m[:,3]>0]
    for flag,bonus in [(region>0,1.5),(hard,6.)]:
        idx=np.flatnonzero(flag)
        m=np.vstack([m,np.stack([idx,idx*0+2,idx*0+1,idx*0+bonus,idx*0+5],1)])
    a=(torch.cat([x,fx])-mu)/sd
    assert torch.isfinite(a).all() and not a.requires_grad
    ix,pr,y=torch.tensor(m[:,0:3].T,dtype=torch.long,device='cuda')
    gt=torch.tensor(d['goal'],device='cuda');last=torch.tensor(d['last'],device='cuda')
    epochs=30;steps=81;seed=1816;batch=128
    gen=torch.Generator().manual_seed(seed)
    def draw(w,n):
        return torch.multinomial(torch.tensor(w,dtype=torch.float),epochs*steps*n,True,generator=gen).reshape(epochs,steps,n)
    sam=draw(m[:,3],batch)
    sw=1+3*hard[seq].any(1)+2*(d['goal'][seq]!=d['last'][seq]).any(1)
    slices=draw(sw,16)
    clips=torch.tensor(seq,device='cuda')[slices.cuda()]
    def loss(model,h,b):
        return F.cross_entropy(model(a[ix[h]],pr[h]),y[h])+sequence_loss(model,a,b,gt,last)
    smoke=copy.deepcopy(init).requires_grad_(True).train()
    optim=torch.optim.AdamW(smoke.parameters())
    test=loss(smoke,sam[0,0].cuda(),clips[0,0]);test.backward()
    assert torch.isfinite(test) and all(torch.isfinite(p.grad).all() for p in smoke.parameters())
    optim.step()
    draws=m[sam.numpy().ravel()]
    proto=dict(epochs=epochs,steps=steps,seed=seed,independent=batch,clips=16,length=8,
        candidates_top=counts,valid_clips=len(seq),smoke=float(test.detach()),
        groups=np.bincount(draws[:,4].astype(int)).tolist(),
        index_hash=hashlib.sha256(sam.numpy().tobytes()+slices.numpy().tobytes()).hexdigest())
    print('smoke',proto)
    torch.manual_seed(seed)
    model=copy.deepcopy(init).requires_grad_(True)
    opt=torch.optim.AdamW(model.parameters(),lr=.00012,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*steps,eta_min=.000005)
    best=-1;curve=[]
    for epoch,batches in enumerate(sam.cuda(),1):
        model.train();losses=[]
        for h,b in zip(batches,clips[epoch-1]):
            opt.zero_grad(set_to_none=True)
            l=loss(model,h,b);l.backward();opt.step();sched.step();losses.append(l.detach())
        model.eval()
        head=(model,mu,sd)
        row=score_chain(branches(head,v),val,vi,branches(head,vf))
        row.update(epoch=epoch,loss=float(torch.stack(losses).mean()))
        assert np.isfinite(row['loss'])
        curve.append(row)
        if row['chain_score']>best:
            best=row['chain_score'];pick=row
            torch.save(dict(weights=model.state_dict(),base=PIN,parent=sha(PARENT/'recovery.pt'),
                epoch=epoch,mu=mu,sd=sd,protocol=proto),path)
        if epoch%5==0:print(epoch,row['chain_score'],pick['epoch'])
    audit()
    dump('selection.json',dict(base=PIN,parent=sha(PARENT/'recovery.pt'),sha256=sha(path),
        splits=read(PARENT/'prepared.json'),protocol=proto,baseline=original,best=pick,curve=curve))
    h=selected()
    assert score_chain(branches(h,v),val,vi,branches(h,vf))['chain_score']==best
    print('selected',pick)
if __name__=='__main__':train()
