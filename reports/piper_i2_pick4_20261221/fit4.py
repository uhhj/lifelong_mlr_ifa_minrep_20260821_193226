"""Supervise a fourth readout with a fixed 50-example training split. No record or test loader."""
from examples4 import *
def loss(m,z):
    out=m(z[:,:88],z[:,88:89])
    br=z[:,95:96]
    reg=(1.-br)*out[:,:6]+br*out[:,6:12]
    diff=(reg-z[:,89:95])/m.scale
    motion=F.smooth_l1_loss(diff,torch.zeros_like(diff),reduction='none',beta=.24).mean(1)
    width=F.binary_cross_entropy_with_logits(out[:,13],z[:,97],reduction='none')
    mixing=F.binary_cross_entropy_with_logits(out[:,12],z[:,96],reduction='none')
    escape=F.binary_cross_entropy_with_logits(out[:,14],z[:,98],reduction='none')
    tmp=torch.stack((motion,width,mixing,escape),1)
    weight=z[:,99:103]
    avg=(tmp*weight).sum(0)/(weight.sum(0)+1.e-7)
    return avg.sum(),avg
def run(ver,steps=2800,batch=512,smoke=False,runid=None,rng=4422):
    seed(rng)
    guard=audit()
    assert readj('audit')['station_digest']==guard['station_digest']
    d,a=bank('train')
    t=time.monotonic()
    examples=sample(d,a,ver,reps=3 if smoke else 14)
    uid=runid if runid else ver
    tag='smoke'if smoke else uid
    assert not (D/('trained_'+tag+'.json')).exists()
    idx=np.unique(d['ep'][a['clean']])
    assert len(idx)==50 and a['clean'].sum()==8146
    data=tensor(examples)
    log('fit',tag,ver,'examples',len(data),'shape',data.shape)
    m=make_model()
    optim=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.009,fused=True)
    rate=torch.optim.lr_scheduler.CosineAnnealingLR(optim,steps,eta_min=.00009)
    reports=[];saved=[];nstep=0;kept=set([steps]) if smoke else set([steps//4,steps//2,3*steps//4,steps])
    totals=torch.zeros(4,device='cuda')
    for k in range(1,steps+1):
        z=data[torch.randint(len(data),(batch,),device='cuda')]
        optim.zero_grad(set_to_none=True)
        obj,parts=loss(m,z)
        obj.backward()
        if k==1 or smoke:
            for name,param in m.named_parameters():
                assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum()>0,name
        optim.step();rate.step()
        totals+=parts.detach();nstep+=1
        if k%200==0 or k in kept or k==1:
            means=array(totals/nstep)
            assert np.isfinite(means).all()
            record=dict(step=k,parts=means.round(6).tolist(),seconds=round(time.monotonic()-t,2),peak_mib=int(torch.cuda.max_memory_reserved()/2**20))
            reports.append(record);log(tag,record)
            nstep=0;totals.zero_()
        if k in kept:
            name=tag+'_%04d'%k
            assert not (D/(name+'.pt')).exists()
            h=pack(name,dict(weights={k:v.cpu().clone() for k,v in m.state_dict().items()},steps=k,seed=rng))
            clone=restore(name).cuda()
            with torch.no_grad():
                testloss,_=loss(clone,z)
                assert torch.isfinite(testloss)
                out=run_logits(m,array(z[:,:88]),array(z[:,88]))
                restored=run_logits(clone,array(z[:,:88]),array(z[:,88]))
                assert np.array_equal(out,restored)
            saved.append(dict(name=name,digest=h,step=k))
    info=dict(id=tag,version=ver,steps=steps,batch=batch,optim='AdamW',seed=rng,population=len(data),
        regions=Counter(examples[:,103].astype(int).tolist()),examples=digest(examples),count=len(idx),windows=int(a['clean'].sum()),
        parameters=sum(v.numel()for v in m.parameters()),trajectory=reports,weights=saved,bank=readj('bank_train')['sha'],
        parent=guard['frozen'],restored=True,finite_gradients=True)
    save('trained_'+tag,info)
    log('PASS',tag)
if __name__=='__main__':
    if sys.argv[1]=='smoke':run('return',8,96,True)
    else:
        assert readj('trained_smoke')['restored']
        for v in sys.argv[1:]:run(v)
