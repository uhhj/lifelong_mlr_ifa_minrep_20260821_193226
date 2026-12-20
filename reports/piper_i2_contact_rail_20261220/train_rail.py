"""Matched training budget, disjoint model selection and no station installation."""
from objective import *
FAMILY='scales'
STEPS=1800
INTERVAL=120
INIT='baseline'
PLANS={k:dict(mode=k,lr=4.8e-5,layers=3,loss=[1.6,1.7,.92,2.35,1.25])for k in MODES}

def get(name):
    p=OUT/(name+'_best.pt')
    a=val(name+'_done')
    assert sha(p)==a['weight'] and a['baseline']==DIGEST and a['jaw']==JAW_HASH
    ck=load(p)
    assert ck['name']==name and ck['mode']==a['config']['mode'] and ck['step']==a['best']['step']
    return ck

def blank(base,config):
    net,params,opt=make(base,(1,1,1,1,config['layers'],config['lr']))
    if INIT!='baseline':net.load_state_dict(get(INIT)['model'])
    return net,params,opt

def banks():
    prep()
    base=model().policy_head
    tr=Bank('train',base);va=Bank('val',base)
    return base,tr,va,tr.draws(STEPS)

def dependencies():
    return {k:sha(OUT/k)for k in ['lineage.py','scaled_input.py','contact_bank.py','railset.py',
             'quality.py','objective.py','train_rail.py']}
def smoke():
    base,tr,va,(ids,seq)=banks()
    results={}
    init_eval=compare(base,va)
    print('baseline',brief(init_eval),flush=True)
    for name,cfg in PLANS.items():
        inc.seed(92)
        net,params,opt=blank(base,cfg)
        tr.select(cfg['mode'])
        vals=[]
        for k in range(2):
            opt.zero_grad(set_to_none=True)
            v,terms=compute(net,tr,ids[k],seq[k],cfg['loss'])
            assert torch.isfinite(v)
            v.backward()
            grad=nn.utils.clip_grad_norm_(params,10.,error_if_nonfinite=True)
            assert grad.item()>0
            opt.step()
            state_safe(base,net)
            vals.append(terms.tolist()+[grad.item()])
        results[name]=vals
        print('smoke',name,rnd(vals,4),flush=True)
    assert clean()
    save(FAMILY+'_plan',dict(plans=PLANS,source=dependencies(),train=tr.schedule,kernel=tr.kernel,
        validation=va.true_n,scoring=sha(OUT/'quality.py'),smoke=results,before=init_eval,initial=INIT,
        before_score=score(init_eval),steps=STEPS,interval=INTERVAL,baseline=DIGEST,jaw=JAW_HASH,
        encoding=sha(OUT/'encoding.json'),when=clock(),unmodified=clean()))
    print('PASS SMOKE',flush=True)

def fit(base,tr,va,batches,name,cfg,plan,loss_fun=compute):
    inc.seed(92)
    ids,seq=batches
    tr.select(cfg['mode']);va.select(cfg['mode'])
    net,params,opt=blank(base,cfg)
    x=ids[0].clone();s=seq[0].clone()
    def gradients():
        opt.zero_grad(set_to_none=True)
        loss,data=loss_fun(net,tr,x,s,cfg['loss'])
        loss.backward()
        norm=nn.utils.clip_grad_norm_(params,10.,foreach=True)
        return torch.cat([data,norm.detach()[None]])
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):warm=gradients()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):captured=gradients()
    graph.replay()
    torch.testing.assert_close(captured,warm,rtol=1.e-3,atol=.0005)
    assert abs(plan['smoke'][name][0][0]-captured[0].item())<.001
    hist=[];best=None;total=torch.zeros_like(captured)
    start=time.monotonic()
    for j in range(1,STEPS+1):
        opt.param_groups[0]['lr']=cfg['lr']*min(1.,j/70.)*(.12+.88*.5*(1+math.cos(math.pi*j/STEPS)))
        x.copy_(ids[j-1]);s.copy_(seq[j-1])
        graph.replay();opt.step();total.add_(captured)
        if j%INTERVAL:continue
        avg=(total/INTERVAL).tolist();total.zero_()
        assert all(math.isfinite(f)for f in avg)
        report=compare(net,va)
        entry=dict(step=j,score=score(report),train=avg,brief=brief(report),elapsed=round(time.monotonic()-start,2))
        assert math.isfinite(entry['score'])
        hist.append(entry)
        if best is None or entry['score']<best['score']:
            best=entry
            savept(name+'_best',dict(step=j,score=best['score'],model=net.state_dict(),mode=cfg['mode'],
                   base=DIGEST,jaw=JAW_HASH,name=name,init=INIT,plan=sha(OUT/(FAMILY+'_plan.json'))))
        print(name,j,brief(report),flush=True)
        save(name+'_history',hist)
    state_safe(base,net)
    path=OUT/(name+'_best.pt')
    ck=load(path)
    net.load_state_dict(ck['model'])
    state_safe(base,net)
    report=compare(net,va)
    assert best['step']==ck['step'] and abs(score(report)-best['score'])<1e-5 and clean()
    result=dict(name=name,config=cfg,steps=STEPS,baseline=DIGEST,jaw=JAW_HASH,init=INIT,
        best=best,weight=sha(path),metrics=report,station_ok=clean(),
        peak_mib=int(torch.cuda.max_memory_reserved()//1048576),at=clock())
    save(name+'_done',result)
    return result
def run():
    plan=val(FAMILY+'_plan')
    assert dependencies()==plan['source'] and plan['plans']==PLANS
    base,tr,va,batches=banks()
    assert tr.schedule['samples']==plan['train']['samples'] and tr.schedule['sequential']==plan['train']['sequential']
    out=[]
    for k,c in PLANS.items():
        if (OUT/(k+'_done.json')).is_file():
            assert get(k)['plan']==sha(OUT/(FAMILY+'_plan.json'))
            out.append(val(k+'_done'))
        else:
            out.append(fit(base,tr,va,batches,k,c,plan))
    best=min(out,key=lambda a:a['best']['score'])
    a={r['name']:dict(step=r['best']['step'],score=r['best']['score'],weight=r['weight'])for r in out}
    assert clean()
    save(FAMILY+'_winner',dict(selected=best['name'],sha=best['weight'],step=best['best']['step'],
                 plan=sha(OUT/(FAMILY+'_plan.json')),scores=a,station_ok=True,at=clock()))
    print('PASS FIT',best['name'],a,flush=True)
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    else:
        assert sys.argv[1]=='fit'
        run()
