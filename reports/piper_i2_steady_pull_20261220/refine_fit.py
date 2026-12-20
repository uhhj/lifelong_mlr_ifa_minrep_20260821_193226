"""Follow-up after observed residual one-sided drift. Preselect only on validation."""
from objective_pull import *
from refine_data import More
from freeze_pull import candidate

# (lateral recovery, rotation retention, empty-context weight,
#  ranking and transverse weights, base regression weight, rate)
SETTINGS={'center':(.21,.60,.60,1.6,1.8,.000055),
          'separate':(.26,.52,1.15,2.4,2.4,.000062),
          'gentle':(.18,.43,.55,1.35,2.9,.00005)}
STEPS2=1800
STEP2=120
def objective(head,b,goal,ix,params,conf,masks):
    orig,stats=cost(head,b,goal,ix,conf)
    p,m,loss,side,weight,lr=params
    mu,_,l=head.forward_fn(b.z[ix])
    v=modal(mu,l)[:,:6]*b.u
    err=(b.j[ix]@(v-goal[0][ix])[:,:,None]).squeeze(-1)
    pos=err[:,:3]+goal[1][ix,:3]
    x,y,z=pos.unbind(1)
    t=b.label[ix]
    sign,mag=masks
    h=lambda a:(1+a.square()).sqrt()-1.
    # Encourage actual movement in addition to small transverse residuals.
    tilt=(h(x*1.7)+h(z*1.7))*((t==PULL)|(t==OPEN)|(t==CLOSE))
    slip=(h(x)+h(y)+h(z))*(t==FREE)
    on=sign[ix]
    app=(h(F.relu(mag[ix]+x*on))+h(F.relu(1.6-y))+.4*h(F.relu(z-.2)))*(on!=0)
    row=side*(.34*tilt+1.75*app)+loss*slip
    total=orig+row.mean()
    return total,torch.cat([stats,row.mean().detach()[None]])
def valid_score(r,p):
    return float(criterion(r)+1.6*(2-p['positive']['correct']-p['negative']['correct'])+
        .4*(2-p['positive']['forward']-p['negative']['forward'])+
        .14*p['empty']['move']+.17*p['proxy']['move']+.22*p['opening']['move']+
        .55*(p['middle']['xabs']+p['middle']['zabs'])+
        .38*(p['closing']['xabs']+p['closing']['zabs'])+
        .55*r['late']['shift']+.58*r['approach']['shift'])
@torch.no_grad()
def assess2(head,b):
    r,_=validate(head,b.base)
    mu,_,l=rawhead(head,b.z[b.n:])
    p=b.extra_scores(numpy(modal(mu,l)[:,:6]*b.u))
    return r,p,valid_score(r,p)
def fit(name,base,tr,va,ids,mask):
    params=SETTINGS[name]
    gain,spin,loss,angle,weight,rate=params
    conf=(1.,weight,1.45,1.3,3,rate)
    def prepare():
        net,pp,opt=make(base,conf)
        net.load_state_dict(candidate()['model'])
        return net,pp,opt
    inc.seed(42)
    target=tr.prepare(gain,spin)
    head,pp,opt=prepare()
    smoke=[]
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        v,_=objective(head,tr,target,ids[step],params,conf,mask)
        v.backward()
        grad=nn.utils.clip_grad_norm_(pp,10.,error_if_nonfinite=True)
        assert torch.isfinite(v)
        smoke.append([v.item(),grad.item()]);opt.step()
    state_safe(base,head)
    print(name,'smoke',rnd(smoke,4),flush=True)
    head,pp,opt=prepare()
    arg=ids[0].clone()
    def backward():
        opt.zero_grad(set_to_none=True)
        v,stats=objective(head,tr,target,arg,params,conf,mask)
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
    assert abs(ret[0].item()+ret[5].item()-smoke[0][0])<.002
    start=time.monotonic()
    total=torch.zeros_like(ret);hist=[];best=None
    for step in range(1,STEPS2+1):
        opt.param_groups[0]['lr']=rate*min(step/70.,1.)*(.12+.88*.5*(1.+math.cos(math.pi*step/STEPS2)))
        arg.copy_(ids[step-1]);graph.replay();opt.step();total.add_(ret)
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
                init=read(D/'selected.json')['sha'],name=name,plan=sha(D/'follow_plan.json')))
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
    base=decoder().policy_head
    tr=More(Samples('train',base),'train',base);va=More(Samples('val',base),'val',base)
    ids=tr.batches(STEPS2)
    condition=tr.aug_app&(abs(tr.error[:,0])>4.)
    masks=(gpu(np.where(condition,np.sign(tr.error[:,0]),0.)).float(),
           gpu(np.minimum(abs(tr.error[:,0])*.14,2.5)).float())
    first=copy.deepcopy(base)
    first.load_state_dict(candidate()['model'])
    r,p,s=assess2(first,va)
    rec=dict(init=read(D/'selected.json')['sha'],score=s,extra=p,settings=SETTINGS,updates=STEPS2,batch=ids.shape[1],
        draws=hashlib.sha256(numpy(ids).astype('<i8').tobytes()).hexdigest(),at=clock(),
        train=sha(D/'train_refined.pt'),valid=sha(D/'val_refined.pt'),
        code={n:sha(D/n)for n in ['refine_data.py','refine_features.py','loss_examples.py','refine_fit.py']})
    save('follow_plan.json',rec)
    print('score before',s,flush=True)
    out=[fit(name,base,tr,va,ids,masks)for name in SETTINGS]
    best=min(out,key=lambda a:a['score'])
    result=dict(chosen=best['name'],step=best['best']['step'],sha=best['head'],
        when=clock(),baseline=WEIGHT,jaw=JAW_HASH,station_ok=unchanged(),
        first=rec['init'],first_score=s,plan=sha(D/'follow_plan.json'),
        alternatives={a['name']:dict(head=a['head'],updates=a['updates'],score=a['score'],step=a['best']['step']) for a in out})
    save('follow.json',result)
    print('FOLLOW',result['chosen'],result['step'],best['score'],flush=True)
if __name__=='__main__':main()
