"""Separate continuation on the locked A22. Preserve previous weights, protocol and results."""
from optimize import *
from augment import train_augmented
FIRST='e657f57423e7409d74a8cb8f3089d57125575f26de64b12c2a5e62b52feb5ce3'
FIRST_TEST='c90802e15260f890821643bdff1980061a9a49a903b61a664d305b9c45952a16'
UNUSED='eadd45e27de27f168178c853ce0f4f7457b65e2114ba63e5335035a39f41c45a'
def locked():
    assert sha(ROOT/'selection.json')==FIRST and sha(ROOT/'check_test.json')==FIRST_TEST
    assert sha(ROOT/'check_reserve.json')==UNUSED
    assert not (ROOT/'push_selection.json').exists()
def run(s,key):
    assert key in ('A23','A24')and not any((ROOT/(key+x)).exists() for x in ['.pt','.json'])
    locked()
    src.ch.setup();audit(s);ctx=init_stage(s)
    cfg=configuration(key);sources=source_hashes(key)
    lib=impl(key)
    data,d=split('train')
    index=Plan()
    data=train_augmented(data,d,index)
    start=teacher_start(data,d)
    cfg.update(continuation=sha(ROOT/'A22.pt'),previous_lock=FIRST,
        extra_training={p:sha(ROOT/p)for p in ('augment.json','augment.py','continuation.py')})
    assert index.note==read(A4DIR/'smoke.json')['sampler']
    assert d['ok'][array(index.I)].all()
    assert np.all(np.diff(d['j'][array(index.I)],axis=2)==1)
    val,v=split('val')
    ev=DemoEval(val,v)
    edge=torch.from_numpy(d['dt']).cuda()
    assert edge.min()>=0
    def get(it):
        return index.batch(it,data,start,True),edge[index.I[it]]
    m=create(ctx,key)
    params=[q for q in m.parameters()if q.requires_grad]
    assert not any(q.requires_grad for q in m.stage_model.parameters())
    fb=Feedback(m)
    smoke=[]
    opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['wd'],fused=True)
    for it in (0,2429):
        batch,age=get(it)
        opt.zero_grad(set_to_none=True)
        loss,_=lib.terms(m,fb,batch,age,True)
        loss.backward()
        assert all(q.grad is not None and torch.isfinite(q.grad).all()for q in params)
        assert torch.isfinite(loss)
        assert not any(q.grad is not None for q in m.stage_model.parameters())
        opt.step()
        smoke.append(float(loss.detach()))
    m.eval()
    with torch.no_grad():
        x,w,f,t,y,ph,s0,inj,own=batch
        z=m.encode(x,w)
        u=Runner(m)
        prefix,_=u.decode(z,w,f,t,s0)
        changed=x.clone();changed[:,16:]=0.
        w0=observations(changed)
        other,_=u.decode(m.encode(changed,w0),w0,f,t,s0)
        assert torch.equal(other[:,:17],prefix[:,:17])
        tokens,_=u.decode(m.encode(x[:,16:],w[:,16:]),w[:,16:],f[:,16:],t[:,16:],prefix[:,16])
        assert torch.equal(prefix[:,16:],tokens)
        _,pr=fb.sample(z,w,f,t,y,s0,torch.full_like(inj,-1),torch.ones_like(own))
        assert torch.equal(prefix[:,:-1,0],pr)
    pre=dict(losses=smoke,causal=True,stage_frozen=True,teacher_endpoints_checked=True,split_actions_match=True,
             inputs=sources,configuration=cfg,sampler=index.note,params=trainables(m))
    save('smoke_'+key,pre)
    print('smoke passed',key,smoke,trainables(m),flush=True)
    del m,opt,fb,params,u
    m=create(ctx,key)
    opt=torch.optim.AdamW([q for q in m.parameters()if q.requires_grad],lr=cfg['lr'],weight_decay=cfg['wd'],fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2430,eta_min=cfg['lr_min'])
    runner=Runner(m);fb=Feedback(m);history=[];best=None;chosen=None
    seed()
    for epoch in range(1,31):
        j0=time.monotonic();values=[];m.train()
        for j in range(81):
            batch,age=get(81*(epoch-1)+j)
            opt.zero_grad(set_to_none=True)
            v,extra=lib.terms(m,fb,batch,age)
            v.backward()
            opt.step();sched.step()
            values.append(torch.cat([v.detach().reshape(1),extra]))
        losses=torch.stack(values)
        assert torch.isfinite(losses).all()
        row=ev.run(runner)
        row.update(epoch=epoch,updates=81*epoch,losses=losses.mean(0).tolist())
        history.append(row)
        if best is None or rank(row)>rank(best):
            best=row;chosen=snapshot(m)
        c=row['counts']
        print(key,epoch,round(row['losses'][0],5),row['score'],
            [c[k]for k in ('full','segment','approach','hold','steady','kept','early_frames','actual_events')],
            'best',best['epoch'],'s',round(time.monotonic()-j0,2),flush=True)
    assert max(history,key=rank)==best and sched.last_epoch==2430
    restore(m,chosen)
    final=ev.run(runner,record=True)
    assert final['counts']==best['counts'] and final['score']==best['score']
    assert sources==source_hashes(key)
    h=private(key,dict(name=key,base=PIN,parent=A4HASH,params=chosen,epoch=best['epoch']))
    result=dict(key=key,configuration=cfg,inputs=sources,weight=h,smoke=sha(ROOT/('smoke_'+key+'.json')),
        history=history,best=best,updates=2430,samples=622080,peak_mib=round(torch.cuda.max_memory_allocated()/2**20),
        validation=final,matched=ev.run(runner,matched=True,record=True))
    locked()
    save(key,result)
    assert ev.run(Runner(model(ctx,key)))['counts']==best['counts']
    audit(s)
    print('selected',key,best,flush=True)
    print('done',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
