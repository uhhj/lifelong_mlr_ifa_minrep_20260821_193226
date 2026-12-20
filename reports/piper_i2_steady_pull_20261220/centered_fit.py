"""Last calibration with exact FK, signed approach rehearsal and fixed response scoring."""
from response_fit import objective as response_loss,assess2
from response_data import *
from objective_pull import make,state_safe
from freeze_pull import candidate

# The scoring function remains identical for every comparison. Train only.
SETTINGS={
 'rail12_arc':(.183,.25,2.2,3.0,3.3,.000009,1.5,1.65,2.5,2.1,2.4,1.35,1.45,.33,1.7,2.2,1.1,1.2),
 'rail12_plane':(.19,.22,2.2,3.1,3.3,.000011,1.65,2.15,2.4,2.6,2.6,1.65,2.05,.43,4.2,4.8,1.3,2.5),
 'rail12_recover':(.2,.24,2.1,2.9,3.25,.000014,1.55,2.15,2.6,3.,2.,1.5,2.35,.48,2.4,8.,2.1,3.0)}
STEPS2=1800
STEP2=120

def augment(b):
    ids=(b.t==PULL)&numpy(b.teach)
    x=b.x
    center=np.median(x[ids],0)
    # Reduce signed drift averaged over distinct on- and off-axis subgroups.
    group=[ids]
    for j,span in [(0,9.),(2,7.)]:
        group.extend([ids&(x[:,j]<center[j]-span),ids&(x[:,j]>center[j]+span)])
    group.extend([ids&(x[:,1]<128.),ids&(x[:,1]>182.)])
    b.region=gpu(np.stack(group,1)).float()
    b.trialq=gpu(b.q).float()
    # Supervise near-approach sign where the observation is off center.
    near=(b.t==APP)&(x[:,1]>125)&(x[:,1]<175)
    b.restore=gpu(np.where(near&(abs(b.error[:,0])>3.5),np.sign(b.error[:,0]),0.)).float()
    b.nominal_x=gpu(b.xyz0[:,0] if hasattr(b,'xyz0') and len(b.xyz0)==len(x) else
               (fk(b.q+numpy(b.anchor))[0]-x)[:,0]).float()

def objective(head,b,goal,ix,params,conf,mask,windows):
    value,terms=response_loss(head,b,goal,ix,params[:14],conf,mask,windows)
    strength,both,priority,ret=params[-4:]
    mu,_,l=head.forward_fn(b.z[ix])
    q=b.trialq[ix]
    v=modal(mu,l)[:,:6]*b.u
    d=xyz(q+v)-xyz(q)
    x,y,z=d.unbind(1)
    p=b.region[ix]
    h=lambda a:(1+a.square()).sqrt()-1.
    centered=(p[:,:,None]*d[:,None,:]).sum(0)/p.sum(0).clamp(min=1.)[:,None]
    group=(h(centered[:,0]*2.)+h(centered[:,2]*2.6)).mean()
    tilt=h(x*1.45)+1.6*h(z*1.8)+.33*h(F.relu(4.45+y))
    lateral=(tilt*p[:,0]).mean()+.55*group
    s=b.restore[ix]
    old=(s*b.nominal_x[ix]).detach()
    rec=F.relu(x*s+torch.maximum(-old,torch.full_like(old,1.35)).clamp(max=3.2))
    support=(h(rec)*(s!=0)*(1.+1.3*(s<0))).mean()
    m=mu[:,:,:6]*b.u
    spans=xyz(q[:,None]+m)-xyz(q)[:,None]
    top=(l.detach()/1.7).softmax(1)
    axes=h(spans[:,:,0]*1.35)+1.2*h(spans[:,:,2]*1.5)
    consensus=(((.82*top+.18/5.)*axes).sum(1)*p[:,0]).mean()
    later=(b.label[ix]==LATE)
    prev=((v-b.anchor[ix])*220.)
    keep=((h(prev[:,3])+.32*h(prev).mean(1))*later).mean()
    aux=strength*lateral+both*support+priority*consensus+ret*keep
    return value+aux,torch.cat([terms,aux.detach()[None]])

def fit(name,base,tr,va,ids,mask):
    params=SETTINGS[name]
    gain,spin,loss,angle,weight,rate,along,empty,mapping,regress,cross,transfer=params[:12]
    conf=(1.,weight,1.45,1.3,2,rate)
    def prepare():
        net,pp,opt=make(base,conf)
        net.load_state_dict(candidate('response')['model'])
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
    assert abs(ret[0].item()+ret[5].item()+ret[6].item()+ret[7].item()-smoke[0][0])<.002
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
                init=read(D/'response.json')['sha'],name=name,plan=sha(D/'centered_plan.json')))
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
    augment(tr)
    ids=tr.batches(STEPS2)
    condition=tr.aug_app&(abs(tr.error[:,0])>4.)
    masks=(gpu(np.where(condition,np.sign(tr.error[:,0]),0.)).float(),
           gpu(np.minimum(abs(tr.error[:,0])*.14,2.5)).float())
    first=copy.deepcopy(base)
    first.load_state_dict(candidate('response')['model'])
    r,p,s=assess2(first,va)
    assert all(v['n']==va.true_n for v in read(D/'response_check.json').values())
    rec=dict(response=[tr.h_params,va.h_params],response_draws=hashlib.sha256(numpy(tr.h_draws(STEPS2)).astype('<i8').tobytes()).hexdigest(),init=read(D/'response.json')['sha'],score=s,extra=p,settings=SETTINGS,updates=STEPS2,batch=ids.shape[1],
        draws=hashlib.sha256(numpy(ids).astype('<i8').tobytes()).hexdigest(),at=clock(),
        timing={sp+'_'+x:sha(D/(sp+'_'+x+'.pt'))for sp in ('train','val')for x in ('delay','pressure')},
        visuals={s:sha(D/(s+'_contrast.pt')) for s in ('train','val')},station_math=[tr.control_sanity,va.control_sanity],bank=sha(D/'bank.pt'),stress={sp:sha(D/(sp+'_stress.pt'))for sp in ('train','val')},
        pairs={sp:sha(D/(sp+'_pairs.pt'))for sp in ('train','val')},
        train=sha(D/'train_refined.pt'),valid=sha(D/'val_refined.pt'),
        code={n:sha(D/n)for n in ['refine_data.py','refine_features.py','loss_examples.py','matched.py','balanced.py','contact_bank.py','stress.py','stress_data.py','distill_data.py','pressure.py','delay.py','events_data.py','contrast_views.py','views_data.py','actuation_data.py','retention_data.py','mixture_data.py','mixture_fit.py','response_check.py','response_data.py','response_fit.py','centered_fit.py','short_response.py','motion_history.py']})
    save('centered_plan.json',rec)
    print('score before',s,flush=True)
    out=[fit(name,base,tr,va,ids,masks)for name in SETTINGS]
    best=min(out,key=lambda a:a['score'])
    result=dict(chosen=best['name'],step=best['best']['step'],sha=best['head'],
        when=clock(),baseline=WEIGHT,jaw=JAW_HASH,station_ok=unchanged(),
        first=rec['init'],first_score=s,plan=sha(D/'centered_plan.json'),
        alternatives={a['name']:dict(head=a['head'],updates=a['updates'],score=a['score'],step=a['best']['step']) for a in out})
    save('centered.json',result)
    print('CENTERED',result['chosen'],result['step'],best['score'],flush=True)
if __name__=='__main__':main()
