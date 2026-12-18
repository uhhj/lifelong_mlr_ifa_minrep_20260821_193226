"""I2 A4. Resume from A2 E23 with the original number of updates and selection metric."""
from refine import *

def smoke(s,ctx):
    data,index,starts,ev=data_for_training()
    reference=baseline(ctx)
    m=create(ctx)
    before=snapshot(m)
    parent=snapshot(reference)
    assert parent and all(torch.equal(v,before[k])for k,v in parent.items())
    expected=read(BASE/'A2.json')['best']
    m.eval()
    first=ev.run(Runner(m))
    assert first['counts']==expected['counts'] and first['score']==expected['score']
    opt,_=optimizer(m)
    fb=Feedback(m)
    phases=torch.bincount(data['aux'][index.I].flatten(),minlength=13).cpu().tolist()
    assert sum(phases)==622080 and min(phases)>0
    report=dict(configuration=config(),inputs=codehash(),sampler=index.note,phase_views=phases,
            baseline=first,inherited_params=sum(v.numel()for v in parent.values()),params=trainables(m))
    checks=[]
    for idx in (0,2429):
        batch=index.batch(idx,data,starts,True)
        x,w,f,t,y,ph,s0,inject,own=batch
        if not idx:
            with torch.no_grad():
                z=m.encode(x,w)
                ref=reference.encode(x[...,-2616:],w)
                assert torch.equal(z,ref)
                assert torch.equal(m.phase(f[:,0],s0),reference.phase(f[:,0],s0))
                report['initial_z_maxdiff']=float((z-ref).abs().max())
        m.train();opt.zero_grad(set_to_none=True)
        value,parts=loss(m,fb,batch,True)
        value.backward()
        assert torch.isfinite(value) and all(p.grad is not None and torch.isfinite(p.grad).all()for p in m.parameters()if p.requires_grad)
        assert all(p.grad is None for p in m.stage_model.parameters())
        checks.append(dict(step=idx,loss=float(value.detach()),parts=parts.cpu().tolist()))
        opt.step()
    m.eval()
    with torch.no_grad():
        z=m.encode(x,w)
        u=Runner(m)
        history,phase=u.decode(z,w,f,t,s0)
        alternate=x.clone()
        alternate[:,16:]=0
        ww=observations(alternate)
        altered,_=u.decode(m.encode(alternate,ww),ww,f,t,s0)
        assert torch.equal(history[:,:17],altered[:,:17])
        tail,_=u.decode(m.encode(x[:,16:],w[:,16:]),w[:,16:],f[:,16:],t[:,16:],history[:,16])
        assert torch.equal(tail,history[:,16:])
        _,p0=fb.sample(z,w,f,t,y,s0,torch.full_like(inject,-1),torch.ones_like(own))
        assert torch.equal(history[:,:-1,0],p0)
        for key in ('core.','wrist.','motion.','fusion.','delta.','substage.','opening.'):
            assert any(not torch.equal(before[k],v)for k,v in snapshot(m).items()if k.startswith(key))
        assert all(torch.equal(a,b)for a,b in zip(m.stage_model.parameters(),reference.stage_model.parameters()))
        assert torch.equal(m.mu,reference.mu)and torch.equal(m.sd,reference.sd)
    report.update(checks=checks,unchanged_prefix=True,unchanged_stage=True,split_actions_match=True,
                  heads_updated=True,finite=True)
    verify(s)
    save('smoke',report)
    print('smoke',first['score'],checks,flush=True)
def train(s,ctx):
    item=read(D/'smoke.json')
    assert item['configuration']==config() and item['inputs']==codehash()
    assert all(item[k]for k in ('unchanged_prefix','unchanged_stage','split_actions_match','finite','heads_updated'))
    assert not any((D/p).exists()for p in ('A4.pt','A4.json','lock.json'))
    data,index,starts,ev=data_for_training()
    assert index.note==item['sampler']
    m=create(ctx)
    assert trainables(m)==item['params']
    opt,sched=optimizer(m)
    fb=Feedback(m);runner=Runner(m)
    history=[];best=None;chosen=None
    seed()
    for epoch in range(1,31):
        t0=time.monotonic()
        m.train()
        journal=[]
        for b in range(81):
            step=(epoch-1)*81+b
            batch=index.batch(step,data,starts,True)
            opt.zero_grad(set_to_none=True)
            v,parts=loss(m,fb,batch)
            v.backward()
            opt.step();sched.step()
            journal.append(torch.cat([v.detach().view(1),parts]))
        values=torch.stack(journal)
        assert torch.isfinite(values).all()
        v,a,b=values.mean(0).tolist()
        result=ev.run(runner)
        result.update(epoch=epoch,updates=epoch*81,train_loss=v,actor_loss=a,aux_loss=b)
        history.append(result)
        if best is None or rank(result)>rank(best):
            best=result
            chosen=snapshot(m)
        c=result['counts']
        print('A4',epoch,'loss',round(v,6),'val',result['score'],
              'full/segments/kept/early',c['full'],c['segment'],c['kept'],c['early_frames'],
              'best',best['epoch'],'seconds',round(time.monotonic()-t0,2),flush=True)
    assert sched.last_epoch==2430 and max(history,key=rank)==best
    restore(m,chosen)
    check=ev.run(runner)
    assert check['counts']==best['counts'] and check['score']==best['score']
    h=private('A4',dict(name='A4',params=chosen,base=PIN,parent=PARENT,epoch=best['epoch']))
    save('A4',dict(best=best,weight_hash=h,epochs=history,smoke=sha(D/'smoke.json'),
                   peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,parameter_count=trainables(m),
                   sampler_digest=index.note['index_sha'],updates=2430,training_windows=622080))
    assert ev.run(Runner(reload(ctx)))['counts']==best['counts']
    verify(s)
    assert codehash()==item['inputs']
    save('lock',dict(base=PIN,parent=PARENT,epoch=best['epoch'],score=best['score'],
                     files={k:sha(D/k)for k in ('smoke.json','A4.pt','A4.json')},inputs=codehash()))
    print('locked',check_lock(),flush=True)
if __name__=='__main__':
    s=Path(sys.argv[1]);src.ch.setup()
    verify(s);ctx=init_stage(s)
    {'smoke':smoke,'train':train}[sys.argv[2]](s,ctx)
    print('done',flush=True)
