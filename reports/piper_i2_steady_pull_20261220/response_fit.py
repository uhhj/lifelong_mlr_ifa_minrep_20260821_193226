"""Incremental six-axis refinement with causal historical response and unchanged runtime."""
from response_data import *
from mixture_fit import objective as single,assess2 as static_metrics
from objective_pull import make,state_safe
from freeze_pull import candidate
# Shared sampling and validation, then three response/anchor trade-offs.
SETTINGS={
 'r6_drift':(.175,.26,2.1,2.8,3.25,.000012,1.50,1.45,2.8,1.8,1.8,1.25,1.1,.32),
 'r6_course':(.184,.24,2.2,2.9,3.25,.000017,1.45,2.30,2.4,2.,2.,1.6,2.6,.50),
 'r6_level':(.18,.24,2.2,3.2,3.25,.000019,1.55,2.05,2.45,2.1,2.3,1.6,4.7,.38)}
STEPS2=1800
STEP2=120

def objective(head,b,goal,ix,params,conf,mask,windows):
    orig,terms=single(head,b,goal,ix,params[:12],conf,mask)
    strength,balance=params[-2:]
    loss=response_cost(head,b,windows,balance)
    # Preserve the two directions of approach, especially off-center recovery.
    mu,_,l=head.forward_fn(b.z[ix])
    v=modal(mu,l)[:,:6]*b.u
    diff=(b.j[ix]@(v-goal[0][ix])[:,:,None]).squeeze(-1)
    x=diff[:,0]+goal[1][ix,0]
    sign,mag=mask
    steer=F.relu(mag[ix]*.8-x)
    asym=.95*((torch.sqrt(1.+steer.square())-1.)*(sign[ix]<0)).mean()
    extra=loss*strength+asym
    return orig+extra,torch.cat([terms,extra.detach()[None]])

@torch.no_grad()
def assess2(head,b):
    r,p,s=static_metrics(head,b)
    p['local']=b.h_metrics(head)
    return r,p,s+1.15*ranking(p['local'])

def fit(name,base,tr,va,ids,mask):
    params=SETTINGS[name]
    gain,spin,loss,angle,weight,rate,along,empty,mapping,regress,cross,transfer=params[:12]
    conf=(1.,weight,1.45,1.3,2,rate)
    def prepare():
        net,pp,opt=make(base,conf)
        net.load_state_dict(candidate('mixture')['model'])
        return net,pp,opt
    inc.seed(42)
    target=tr.prepare(gain,spin)
    head,pp,opt=prepare()
    windows=tr.h_draws(STEPS2)
    smoke=[]
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        v,_=objective(head,tr,target,ids[step],params,conf,mask,windows[step])
        v.backward()
        grad=nn.utils.clip_grad_norm_(pp,10.,error_if_nonfinite=True)
        assert torch.isfinite(v)
        smoke.append([v.item(),grad.item()]);opt.step()
    state_safe(base,head)
    print(name,'smoke',rnd(smoke,4),flush=True)
    head,pp,opt=prepare()
    arg=ids[0].clone();env=windows[0].clone()
    def backward():
        opt.zero_grad(set_to_none=True)
        v,stats=objective(head,tr,target,arg,params,conf,mask,env)
        v.backward()
        norm=nn.utils.clip_grad_norm_(pp,10.,foreach=True)
        return torch.cat([stats,norm.detach()[None]])
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):tmp=backward()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):ret=backward()
    graph.replay()
    torch.testing.assert_close(ret,tmp,atol=.0002,rtol=.002)
    assert abs(ret[0].item()+ret[5].item()+ret[6].item()-smoke[0][0])<.002
    start=time.monotonic()
    total=torch.zeros_like(ret);hist=[];best=None
    for step in range(1,STEPS2+1):
        opt.param_groups[0]['lr']=rate*min(step/70.,1.)*(.12+.88*.5*(1.+math.cos(math.pi*step/STEPS2)))
        arg.copy_(ids[step-1]);env.copy_(windows[step-1]);graph.replay();opt.step();total.add_(ret)
        if step%STEP2:continue
        loss=(total/STEP2).tolist();total.zero_()
        assert all(math.isfinite(a)for a in loss)
        a,b,score=assess2(head,va)
        assert math.isfinite(score)
        row=dict(step=step,score=score,summary=brief(a),residual=b,train=loss,elapsed=round(time.monotonic()-start,2))
        hist.append(row)
        if best is None or score<best['score']:
            best=row
            pt(name+'_best.pt',dict(model=head.state_dict(),updates=step,base=WEIGHT,jaw=JAW_HASH,
                init=read(D/'mixture.json')['sha'],name=name,plan=sha(D/'response_plan.json')))
        print(name,step,rnd(score),rnd([b['positive']['correct'],b['negative']['correct'],b['empty']['move'],b['middle']['joint']],3),flush=True)
        save(name+'_history.json',hist)
    state_safe(base,head)
    cp=load(D/(name+'_best.pt'));head.load_state_dict(cp['model'])
    r,p,n=assess2(head,va)
    assert abs(n-best['score'])<1.e-5 and best['step']==cp['updates']
    out=dict(name=name,smoke=smoke,score=n,best=best,metrics=r,extra=p,head=sha(D/(name+'_best.pt')),
         peak_mib=torch.cuda.max_memory_reserved()//1048576,station_ok=unchanged(),updates=STEPS2)
    save(name+'_done.json',out)
    return out
def main():
    init()
    assert not any((D/(name+ext)).exists()for name in SETTINGS for ext in ('_best.pt','_history.json','_done.json'))
    base=decoder().policy_head
    tr=Response(Samples('train',base),'train',base);va=Response(Samples('val',base),'val',base)
    tr.preserve(base);va.preserve(base)
    ids=tr.batches(STEPS2)
    condition=tr.aug_app&(abs(tr.error[:,0])>4.)
    masks=(gpu(np.where(condition,np.sign(tr.error[:,0]),0.)).float(),
           gpu(np.minimum(abs(tr.error[:,0])*.14,2.5)).float())
    first=copy.deepcopy(base)
    first.load_state_dict(candidate('mixture')['model'])
    r,p,s=assess2(first,va)
    assert all(v['n']==va.true_n for v in read(D/'response_check.json').values())
    rec=dict(response=[tr.h_params,va.h_params],response_draws=hashlib.sha256(numpy(tr.h_draws(STEPS2)).astype('<i8').tobytes()).hexdigest(),init=read(D/'mixture.json')['sha'],score=s,extra=p,settings=SETTINGS,updates=STEPS2,batch=ids.shape[1],
        draws=hashlib.sha256(numpy(ids).astype('<i8').tobytes()).hexdigest(),at=clock(),
        timing={sp+'_'+x:sha(D/(sp+'_'+x+'.pt'))for sp in ('train','val')for x in ('delay','pressure')},
        visuals={s:sha(D/(s+'_contrast.pt')) for s in ('train','val')},station_math=[tr.control_sanity,va.control_sanity],bank=sha(D/'bank.pt'),stress={sp:sha(D/(sp+'_stress.pt'))for sp in ('train','val')},
        pairs={sp:sha(D/(sp+'_pairs.pt'))for sp in ('train','val')},
        train=sha(D/'train_refined.pt'),valid=sha(D/'val_refined.pt'),
        code={n:sha(D/n)for n in ['refine_data.py','refine_features.py','loss_examples.py','matched.py','balanced.py','contact_bank.py','stress.py','stress_data.py','distill_data.py','pressure.py','delay.py','events_data.py','contrast_views.py','views_data.py','actuation_data.py','retention_data.py','mixture_data.py','mixture_fit.py','response_check.py','response_data.py','response_fit.py','short_response.py','motion_history.py']})
    save('response_plan.json',rec)
    print('score before',s,flush=True)
    out=[fit(name,base,tr,va,ids,masks)for name in SETTINGS]
    best=min(out,key=lambda a:a['score'])
    result=dict(chosen=best['name'],step=best['best']['step'],sha=best['head'],
        when=clock(),baseline=WEIGHT,jaw=JAW_HASH,station_ok=unchanged(),
        first=rec['init'],first_score=s,plan=sha(D/'response_plan.json'),
        alternatives={a['name']:dict(head=a['head'],updates=a['updates'],score=a['score'],step=a['best']['step']) for a in out})
    save('response.json',result)
    print('RESPONSE',result['chosen'],result['step'],best['score'],flush=True)
if __name__=='__main__':main()
