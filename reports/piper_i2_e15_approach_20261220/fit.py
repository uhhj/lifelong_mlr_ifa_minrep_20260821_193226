"""Budget-matched I2 head experiments. Selection reads only the validation demos."""
from objective import *
import datetime
def train(name,net,tr,va):
    subset,k,paired=RUNS[name]
    path=OUT/(name+'_done.json')
    if path.exists():
        print('complete',name);return read(path)
    inc.seed(42)
    ids=order(tr,subset,paired)
    goal=tr.labels(k)
    head,opt=make(net.policy_head)
    static=ids[0].clone()
    params=list(head.parameters())
    def f(ix):
        opt.zero_grad(set_to_none=True)
        val,stats=loss(head,tr,goal,ix,paired)
        val.backward()
        norm=nn.utils.clip_grad_norm_(params,10.,foreach=True)
        return torch.cat([stats,norm.detach()[None]])
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):tmp=f(static)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):stats=f(static)
    graph.replay()
    torch.testing.assert_close(stats,tmp,atol=.0001,rtol=.001)
    start=time.monotonic()
    vals=torch.zeros_like(stats)
    records=[]
    best=None
    for step in range(1,STEPS+1):
        rate=.00010*min(step/80.,1.)*(.12+.88*.5*(1.+math.cos(math.pi*step/STEPS)))
        opt.param_groups[0]['lr']=rate
        static.copy_(ids[step-1])
        graph.replay()
        opt.step()
        vals.add_(stats)
        if step%INTERVAL:continue
        ls=(vals/INTERVAL).tolist()
        vals.zero_()
        assert all(math.isfinite(v) for v in ls)
        v=evaluate(head.eval(),va)
        head.train()
        rec=dict(step=step,loss=ls,val=v,lr=rate,elapsed=round(time.monotonic()-start,2))
        records.append(rec)
        if best is None or v['score']<best['val']['score']:
            best=rec
            pt(name+'_best.pt',dict(model=head.state_dict(),base=FROZEN,jaw=JAW_HASH,variant=name,updates=step))
        print(name,step,round(ls[0],4),round(v['score'],4),'x',round(v['overshoot_x'],3),'j6',round(v['j6_early_deg'],3),
              'keep',round(v['late_deg'],3),'time',rec['elapsed'],flush=True)
        save(name+'_history.json',records)
    assert unchanged()
    assert all(p.grad is None for p in net.parameters())
    assert all(torch.isfinite(v).all()for v in head.parameters())
    pt(name+'_end.pt',dict(model=head.state_dict(),base=FROZEN,jaw=JAW_HASH,variant=name,updates=STEPS))
    saved=load(OUT/(name+'_best.pt'))
    head.load_state_dict(saved['model'])
    v=evaluate(head.eval(),va)
    assert saved['updates']==best['step'] and abs(v['score']-best['val']['score'])<1.e-6
    done=dict(variant=name,base=FROZEN,jaw=JAW_HASH,count=subset,correction=k,paired=paired,batch=128,updates=STEPS,
        samples=torch.bincount(tr.kind[ids].flatten(),minlength=7).tolist(),
        phases=torch.bincount(tr.phase[ids].flatten(),minlength=6).tolist(),
        best=best,sha=sha(OUT/(name+'_best.pt')),end_sha=sha(OUT/(name+'_end.pt')),
        peak_mib=torch.cuda.max_memory_reserved()/1048576,
        frozen_ok=unchanged(),duration=round(time.monotonic()-start,2))
    save(path.name,done)
    return done
if __name__=='__main__':
    setup()
    spec=read(OUT/'smoke.json')
    assert len(spec['samples'])==8
    features={f:sha(OUT/f)for f in ('common.py','latent.py','windows.py','objective.py','fit.py','split.json',
                                    'smoke.json','train_latent.json','val_latent.json')}
    if (OUT/'plan.json').exists():assert read(OUT/'plan.json')['features']==features
    save('plan.json',dict(features=features,variants=RUNS,batch=128,interval=INTERVAL,updates=STEPS,
                          initial=FROZEN,seed=42,selection='validation only, minimize windows.score'))
    net=decoder()
    tr=Bank('train',net.policy_head);va=Bank('val',net.policy_head)
    records=[train(name,net,tr,va)for name in RUNS]
    best=min(records,key=lambda x:x['best']['val']['score'])
    print('validation winner',best['variant'],best['best']['step'],flush=True)
    save('selection.json',dict(all=records,selected=best['variant'],step=best['best']['step'],sha=best['sha'],
        selected_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),station_ok=unchanged()))
