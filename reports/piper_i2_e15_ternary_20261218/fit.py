"""Train only the new head. No recorded deployment input is read for fitting."""
from ternary import *
import math
def main():
    setup();check()
    assert not (ROOT/'ternary.pt').exists()
    featureset={};details={}
    for sp in ['train','val']:
        ds=details[sp]=labels(sp)
        x,goal,near,mask=load(JAW/f'{sp}_private.pt')
        assert np.array_equal(mask.numpy(),ds[1]) and np.array_equal(goal.numpy(),ds[2])
        assert not x['full'].requires_grad and torch.isfinite(x['full']).all()
        featureset[sp]=x['full'].cuda()
        print(sp,ds[-1])
    y,valid,_,_,_,_=details['train']
    score_y=torch.tensor(y,device='cuda')
    x=featureset['train'];v=featureset['val']
    mu=x[valid].mean(0);sd=x[valid].std(0).clamp_min(.001)
    x=(x-mu)/sd;v=(v-mu)/sd
    # Smoke test on a separate, disposable head.
    smoke=Ternary(x.size(1)).cuda()
    probe=torch.tensor(np.concatenate([np.flatnonzero(valid&(y==c))[:12]for c in range(3)]),device='cuda')
    opt=torch.optim.AdamW(smoke.parameters())
    loss=F.cross_entropy(smoke(x[probe]),score_y[probe])
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all()for p in smoke.parameters())
    opt.step()
    print('smoke',float(loss.detach()))
    epochs=30;batch=256;steps=math.ceil(int(valid.sum())/batch)
    weights=torch.tensor(np.array([6.,1.,9.])[y]*valid,dtype=torch.float32)
    ids=torch.multinomial(weights,epochs*steps*batch,True,generator=torch.Generator().manual_seed(1815)).view(epochs,steps,batch)
    assert valid[ids.numpy()].all()
    protocol=dict(seed=1815,epochs=epochs,batch=batch,steps=steps,weights=[6,1,9],span=4,
        classes=['close','hold','open'],draws=np.bincount(y[ids.numpy()].ravel()).tolist(),
        index_sha=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),smoke_loss=float(loss.detach()))
    print(protocol)
    torch.manual_seed(1815)
    head=Ternary(x.size(1)).cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.0007,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*steps,eta_min=.00003)
    best=-1;curve=[]
    for epoch,batches in enumerate(ids.cuda(),1):
        head.train();losses=[]
        for ix in batches:
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(head(x[ix]),score_y[ix])
            loss.backward();opt.step();sched.step()
            losses.append(loss.detach())
        head.eval()
        with torch.no_grad():
            result=evaluate(head(v).argmax(1).cpu().numpy(),details['val'])
            result.update(epoch=epoch,loss=float(torch.stack(losses).mean()))
            assert np.isfinite(result['loss'])
            curve.append(result)
            if result['score']>best:
                best=result['score'];pick=result
                torch.save(dict(weights=head.state_dict(),mu=mu,sd=sd,epoch=epoch,base=PIN,protocol=protocol),ROOT/'ternary.pt')
            if epoch%5==0:print(epoch,result['score'],pick['epoch'])
    assert sha(CP)==PIN
    save('selection.json',dict(base=PIN,sha256=sha(ROOT/'ternary.pt'),protocol=protocol,
        splits={k:v[-1]for k,v in details.items()},params=sum(p.numel()for p in head.parameters()),best=pick,curve=curve))
    with torch.inference_mode():
        pred=infer(locked(),featureset['val']).argmax(1).cpu().numpy()
        assert evaluate(pred,details['val'])['score']==best
    print('selected',pick)
if __name__=='__main__':main()
