"""Only update parameters inside Steady's GMM. All scoring and targets are offline."""
from study import *
# Each candidate starts from exactly the same tensor values.
# Fields: phase-target blend, teacher weight, lateral/vertical priority,
# trajectory weight after release, shared layer count, learning rate.
RUNS={
 'readout':(.90,1.5,1.25,1.,0,.00018),
 'track':(.55,1.45,.85,.94,3,.000065),
 'rail':(.93,1.7,1.3,1.04,3,.000075),
 'steady_pull':(1.,2.6,1.75,1.35,2,.00010)
}
STEPS=2400
INTERVAL=120
def make(base,conf):
    n=conf[-2];rate=conf[-1]
    head=copy.deepcopy(base).eval().requires_grad_(False)
    if n:
        for layer in list(head.share)[-2*n+1:]:
            layer.requires_grad_(True)
    head.mean_layer.requires_grad_(True)
    learn=[p for p in head.parameters()if p.requires_grad]
    opt=torch.optim.AdamW(learn,lr=rate,weight_decay=0.,fused=True)
    return head,learn,opt

def cost(head,b,targets,idx,conf):
    alpha,teacher,precision,release,_,_=conf
    mu,_,logit=head.forward_fn(b.z[idx])
    mu=mu[:,:,:6]
    labels,geo=targets
    y=labels[idx]
    t=b.label[idx]
    arm=mu*b.u
    dq=arm-y[:,None]
    j=b.j[idx]
    err=dq@j.transpose(1,2)
    def h(v):return (1.+v.square()).sqrt()-1.
    anchor=~b.teach[idx]
    near=t==APP
    loading=(t==CLOSE)|(t==PULL)
    opening=(t==OPEN)|(t==FREE)
    master=b.l0[idx].softmax(-1)
    # Compute distances in the observed tangent frame, then validate using exact FK.
    joint=h(dq*45.).mean(2)
    xz=h(err[:,:,:3:2]*.63).mean(-1)
    along=h(err[:,:,1]/3.)
    attitude=h(err[:,:,3:]*54.).mean(2)
    xyz=err[:,:,:3]+geo[idx,None,:3]
    guided=torch.where(loading,precision,torch.where(opening,release,1.))
    penalties=(h(F.relu(-xyz[:,:,2]-.45))*.52+h(F.relu(xyz[:,:,2]-1.1))*.3+
               .25*h(F.relu(abs(xyz[:,:,0])-.65)))
    backward=h(F.relu(xyz[:,:,1]+2.4))
    mid=(t==PULL)&(geo[idx,1]<-3.)
    # These costs are evaluated within training only. The deployed distribution
    # and its maximum-probability component are decoded with the original code.
    hold=penalties*(loading|opening)[:,None]+.62*backward*mid[:,None]
    detach=h(F.relu(-xyz[:,:,1]-.6))*opening[:,None]
    direction=h(F.relu(-xyz[:,:,2]+1.5))*((t==EXIT)&(geo[idx,2]>2.))[:,None]
    loss=1.2*joint+.48*attitude+2.15*guided[:,None]*xz+.95*along+guided[:,None]*hold+.6*release*detach+.25*direction
    selected=loss.gather(1,logit.argmax(-1,keepdim=True))[:,0]
    soft=(loss*(logit/.7).softmax(-1)).sum(-1)
    w=torch.where(anchor,teacher,torch.where((t==FREE),.55,1.0))
    w=w*torch.where((near&(~anchor)),.68,1.)
    w=w*torch.where((near&anchor),1.35,1.)
    supervised=(w*(.65*selected+.35*soft)).mean()
    preserve=((mu-b.m0[idx]).square().sum(-1)*master).sum(-1)
    prior=F.kl_div(logit.log_softmax(-1),master,reduction='none').sum(-1)
    reg=(torch.where(anchor,teacher,.18)*(.55*prior+1.5*preserve)).mean()
    total=supervised+reg
    return total,torch.stack([x.detach()for x in [total,supervised,reg,hold.mean(),detach.mean()]])
def state_safe(base,head):
    for k,v in base.state_dict().items():
        if k.startswith(('logits_layer','logstd_layer')):
            assert torch.equal(v,head.state_dict()[k]),k
        if k.startswith('mean_layer'):
            assert torch.equal(v[6::7],head.state_dict()[k][6::7]),k
    assert all(torch.isfinite(v).all()for v in head.parameters())
    assert all(p.grad is None for p in base.parameters())

def smoke():
    init()
    net=decoder();base=net.policy_head
    tr=Samples('train',base)
    valid=Samples('val',base)
    ixs=tr.batches(STEPS)
    sa=hashlib.sha256(numpy(ixs).astype('<i8').tobytes()).hexdigest()
    score,number=validate(base,valid)
    print('baseline',round(number,4),brief(score),flush=True)
    stats={}
    for name,conf in RUNS.items():
        head,params,opt=make(base,conf)
        target=tr.make_targets(conf[0])
        rec=[]
        for j in range(3):
            ids=ixs[j]
            opt.zero_grad(set_to_none=True)
            loss,stat=cost(head,tr,target,ids,conf)
            loss.backward()
            grad=nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True)
            assert torch.isfinite(stat).all()
            opt.step()
            rec.append([loss.item(),grad.item()])
        assert not torch.equal(head.mean_layer.weight,base.mean_layer.weight)
        state_safe(base,head)
        stats[name]=dict(batches=rec,params=sum(p.numel()for p in params))
        print('smoke ok',name,rnd(rec,4),flush=True)
    assert unchanged()
    plan=dict(arms=RUNS,updates=STEPS,batch=ixs.shape[1],interval=INTERVAL,sample_sha=sa,
              pools=[dict(source=label,records=len(arr),draw=n)for arr,n,label in tr.pools()],
              trained_rows=len(tr.q),val_rows=len(valid.q),smoke=stats,baseline=score,baseline_score=number,
              selection='fixed score on demo validation + unrelated historical validation + corresponding probes',
              train_data={p:sha(D/p)for p in ['integrity.json','train_goals.json','train_rail.json','train_supp.json','val_goals.json','val_rail.json','val_supp.json']},
              training_code={p.name:sha(p)for p in D.glob('*.py')if p.name in ['basis.py','segments.py','features.py','extension.py','targets.py','study.py','objective_pull.py']},
              peak_mib=torch.cuda.max_memory_reserved()//1048576,at=clock())
    save('smoke.json',plan)
    print('PASS',plan['batch'],plan['peak_mib'],flush=True)

if __name__=='__main__':smoke()
