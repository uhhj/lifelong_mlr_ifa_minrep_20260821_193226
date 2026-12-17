"""Matched batches; only the heads have trainable weights. No field inputs."""
from jaw import *
import math,time

def get(sp):
    return torch.load(HERE/f'{sp}_private.pt',map_location='cuda',weights_only=True)
def main():
    setup()
    checked=read(HERE/'checked.json')
    assert checked['smoke'] and checked['base']==sha(CP)
    tr,y,near,valid=get('train')
    va,yv,ev,v=get('val')
    batch=256;epochs=30;steps=math.ceil(int(valid.sum())/batch)
    wt=(1+4*near.float())*valid.float()
    ids=torch.multinomial(wt.cpu(),epochs*steps*batch,replacement=True,
            generator=torch.Generator().manual_seed(1715)).view(epochs,steps,batch)
    assert valid.cpu()[ids].all()
    sampling=dict(seed=1715,batch=batch,steps=steps,epochs=epochs,draws=ids.numel(),
        near_draws=int(near.cpu()[ids].sum()),ids_digest=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        factor=5,radius=12,lr=.0007,weight_decay=.01)
    ids=ids.cuda()
    print(sampling)
    report=dict(protocol=sampling,models={})
    for mode in MODES:
        torch.manual_seed(1715)
        x=tr[mode];xv=va[mode]
        center=x[valid].mean(0);scale=x[valid].std(0).clamp_min(.001)
        x=(x-center)/scale;xv=(xv-center)/scale
        head=Head(x.shape[1]).cuda()
        opt=torch.optim.AdamW(head.parameters(),lr=sampling['lr'],weight_decay=.01,fused=True)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*steps,eta_min=.00003)
        best=1e10;curve=[]
        for epoch,bt in enumerate(ids,1):
            head.train()
            losses=[]
            for ix in bt:
                opt.zero_grad(set_to_none=True)
                loss=F.binary_cross_entropy_with_logits(head(x[ix]),y[ix])
                loss.backward()
                opt.step();sched.step();losses.append(loss.detach())
            with torch.no_grad():
                head.eval()
                p=head(xv).sigmoid()
                err=(p-yv)**2
                near_err=err[ev&v].mean()
                other_err=err[~ev&v].mean()
                score=float(.5*(near_err+other_err))
                assert np.isfinite(score)
                item=dict(epoch=epoch,bce=float(torch.stack(losses).mean()),score=score,
                          release_brier=float(near_err),other_brier=float(other_err),
                          accuracy=float(((p[v]>=.5)==yv[v].bool()).float().mean()))
                curve.append(item)
                if score<best:
                    best=score;selection=item
                    torch.save(dict(weights=head.state_dict(),center=center,scale=scale,mode=mode,base=PIN,
                        epoch=epoch,dim=x.shape[1],validation=selection,protocol=sampling),HERE/f'{mode}.pt')
                if epoch%5==0:print(mode,epoch,item['bce'],score,selection['epoch'])
        fname=HERE/f'{mode}.pt'
        head2,mu,sd=head_from(fname)
        with torch.no_grad():
            p=head2((va[mode]-mu)/sd).sigmoid()
            err=(p-yv)**2
            assert abs(float(.5*(err[ev&v].mean()+err[~ev&v].mean()))-best)<1e-7
        print('selected',mode,selection)
        report['models'][mode]=dict(selected=selection,curve=curve,sha256=sha(fname),
            trainable=sum(p.numel()for p in head.parameters()))
    assert sha(CP)==PIN
    write('selection.json',report)
if __name__=='__main__':main()
