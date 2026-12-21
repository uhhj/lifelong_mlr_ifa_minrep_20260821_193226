"""Only the new head is trainable. Fit data, scales and augmentations use the training split only."""
from skill5 import *
import time
def make(b,name):
    return Skill(*stats(b),vision=1. if name!='nudge'else .65,drop=.23)
def model_file(tag,j):return D/f'{tag}_{j:04d}.pt'
def load_net(tag,j):
    f=model_file(tag,j);v=get('training_'+tag)
    assert sha(f)==v['saved'][str(j)]
    t=unpack(f)
    assert t['parent']==sha(D/'audit.json') and t['stability']==sha(D/'stability.json')
    net=Skill(np.zeros(248,'f'),np.ones(248,'f'),t['vision'],.23)
    net.load_state_dict(t['net'],strict=True)
    return net.requires_grad_(False).eval()
def fit(b,name,smoke):
    sx=50741;init(sx)
    start=time.perf_counter()
    model=make(b,name).cuda()
    init0=digest(torch.cat([p.detach().flatten() for p in model.parameters()]).cpu().numpy())
    data,size=population(b,name,sx+22)
    device=torch.as_tensor(data,device='cuda')
    opt=torch.optim.AdamW(model.parameters(),lr=.00175,weight_decay=.007,fused=True)
    n=12 if smoke else 2400
    batch=64 if smoke else 768
    tag=('smoke_'if smoke else '')+name
    assert not (D/('training_'+tag+'.json')).exists()
    steps=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n,eta_min=.00009)
    curves=[];saved={};tail=[];hist=np.zeros(4,dtype=int)
    ids=torch.randint(len(device),(n,batch),device='cuda')
    counts=torch.bincount(device[ids,248].long().flatten(),minlength=4).cpu().tolist()
    for it in range(1,n+1):
        sample=device[ids[it-1]]
        opt.zero_grad(set_to_none=True)
        val,summary=loss(model,sample)
        val.backward()
        if it==1:
            assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in model.parameters())
            grad=sum(p.grad.abs().sum().item()for p in model.parameters());assert grad>0
        opt.step();steps.step()
        tail.append(torch.cat([val.detach().reshape(1),summary.detach()]))
        if it in (1,n) or it%100==0:
            z=torch.stack(tail).mean(0).cpu().numpy();tail=[]
            assert np.isfinite(z).all()
            curves.append([it,*z])
        if it==n or it%300==0:
            emit(tag,it,curves[-1][1],round(time.perf_counter()-start,2))
            assert not model_file(tag,it).exists()
            saved[it]=put(f'{tag}_{it:04d}',dict(net={k:v.detach().cpu()for k,v in model.state_dict().items()},
                parent=sha(D/'audit.json'),stability=sha(D/'stability.json'),key=tag,updates=it,vision=model.vision))
    assert all(torch.isfinite(p).all()for p in model.parameters())
    v=dict(updates=n,seed=sx,grad=grad,parameters=sum(p.numel()for p in model.parameters()),batch=batch,
        seconds=time.perf_counter()-start,initial=init0,peak=torch.cuda.max_memory_reserved()/2**20,
        sampler=size,draws=counts,rows=len(data),curves=curves,saved=saved,sp='train',count=50,
        data_sha=get('place_train')['private'],smoke=smoke)
    out('training_'+tag,v)
    m=load_net(tag,n)
    x=tensor=torch.from_numpy(data[:24,:248])
    with torch.inference_mode():
        y=m(x);angle,code,probs=decide(*y)
        assert y[0].shape==(24,4,6) and y[1].shape==(24,4)
        assert torch.isfinite(angle).all()and torch.isfinite(probs).all()
        assert set(WIDTH[probs.argmax(1).numpy()]).issubset({30.,55.,5.})
    return v
if __name__=='__main__':
    init();audit_pre()
    b=bank('train');assert len(np.unique(b['ep'][b['valid']]))==50
    small=sys.argv[1]=='smoke';assert small or sys.argv[1]=='fit'
    for k in sys.argv[2:]:
        if not small:assert get('smoke_ok')[k]
        fit(b,k,small)
    if small:out('smoke_ok',{k:True for k in sys.argv[2:]})
    emit('DONE',state()['station_files'])
