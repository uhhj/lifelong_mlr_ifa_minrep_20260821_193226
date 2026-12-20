"""Select among motion-distilled models only on held-out demo and archive groups."""
from objective_pull import *
from events_data import EventSet
from freeze_pull import candidate
# Lateral gain, pose retention, unloading weight, transverse emphasis,
# anchoring, learning rate, axial emphasis. Same sample schedule in each run.
SETTINGS={'settle':(.175,.31,1.50,2.95,2.90,.000036,1.65,.38),
          'detach':(.17,.26,1.65,3.15,2.8,.000041,1.75,1.60),
          'release':(.18,.25,1.85,3.0,3.1,.000038,1.15,2.80),
          'carry':(.165,.30,2.3,3.15,2.95,.000034,1.85,.09)}
STEPS2=1800
STEP2=120
def objective(head,b,goal,ix,params,conf,masks):
    orig,stats=cost(head,b,goal,ix,conf)
    p,m,teacher,side,weight,lr,force,empty=params
    mu,_,l=head.forward_fn(b.z[ix])
    v=modal(mu,l)[:,:6]*b.u
    err=(b.j[ix]@(v-goal[0][ix])[:,:,None]).squeeze(-1)
    pos=err[:,:3]+goal[1][ix,:3]
    x,y,z=pos.unbind(1)
    t=b.label[ix]
    sign,mag=masks
    h=lambda a:(1+a.square()).sqrt()-1.
    # Encourage actual movement in addition to small transverse residuals.
    tilt=(h(x*1.9)+h(z*2.15))*((t==PULL)|(t==OPEN)|(t==CLOSE))
    slip=(h(x)+h(y)+h(z))*(t==FREE)
    on=sign[ix]
    app=(h(F.relu(mag[ix]+x*on))+h(F.relu(1.6-y))+.4*h(F.relu(z-.2)))*(on!=0)
    progress=goal[1][ix,1]
    pull=(t==PULL)&(progress<-3.)
    activity=(.55*h(F.relu(y+4.65))+.39*h((y-progress)/1.75))*pull
    clear=(h(F.relu(-y-.55))+.65*h(z))*(t==OPEN)
    alignment=h(err[:,3:]*68.).mean(1)*((t==PULL)|(t==CLOSE)|(t==OPEN))
    dy=(b.j[ix,1]*(v-b.trusted[ix])).sum(1)
    hold=h(F.relu(dy-.20))*b.loaded[ix]+.26*h(dy)*(t==CLOSE)
    steer=.65*h(F.relu(1.25-x))*(b.recover[ix]&(on<0))
    row=.29*alignment+side*(.37*tilt+1.25*app+steer)+teacher*hold+force*activity+1.35*clear
    # Supervise stability without any event detection in the control path.
    contact=b.contact[ix]
    close=h(F.relu(-y-.22))+.38*h(y*.75)
    lateral=1.2*h(z*2.1)+.6*h(x*1.6)
    row+=.65*lateral*(t==PULL)+empty*slip*b.special[ix]+1.1*close*(t==CLOSE)
    row+=contact*(lateral+1.4*close)+.64*h(F.relu(-y-.3))*(t==OPEN)
    # Preserve longitudinal progress at visual offsets from the guide teacher.
    row+=.8*h(F.relu(dy-.3))*b.loaded[ix]
    total=orig+row.mean()
    return total,torch.cat([stats,row.mean().detach()[None]])
def valid_score(r,p):
    pair=p['paired']
    paired_cost=2.0*(1-pair['aligned'])+1.12*(1-pair['along'])+.39*pair['xz']+.06*pair['atrest']
    v=p['stress']
    difficult=2.2*(1-v['hold']['stable'])+1.1*(1-v['hold']['strong'])+.38*v['hold']['transverse']
    difficult+=.18*v['low']['drift']+.29*v['clear']['drift']+.09*v['miss']['drift']
    difficult+=.33*v['offset']['transverse']+.95*(1-v['travel']['stable'])+.24*v['travel']['transverse']
    saved=p['axial']
    stability=.26*saved['slack']+2.1*(1-saved['keep'])+1.4*saved['slower']
    e=p['events']
    contact=1.4*e['settling']['outward']+.15*e['settling']['move']+.22*e['lag']['move']+.15*e['opening']['move']
    contact+=.17*e['miss']['move']+.15*e['delayed']['move']+2.35*(1.-e['contact']['clean'])+.32*e['contact']['avgz']
    return float(criterion(r)+contact+paired_cost+.4*difficult+stability+1.6*(2-p['positive']['correct']-p['negative']['correct'])+
        .4*(2-p['positive']['forward']-p['negative']['forward'])+
        .14*p['empty']['move']+.17*p['proxy']['move']+.22*p['opening']['move']+
        .55*(p['middle']['xabs']+p['middle']['zabs'])+
        .38*(p['closing']['xabs']+p['closing']['zabs'])+
        .55*r['late']['shift']+.58*r['approach']['shift'])
@torch.no_grad()
def assess2(head,b):
    r,_=validate(head,b.base)
    mu,_,l=rawhead(head,b.z[b.n:])
    arm=numpy(modal(mu,l)[:,:6]*b.u)
    p=b.extra_scores(arm)
    p['stress']=b.stress_scores(head,arm)
    p['axial']=b.longitudinal(head,arm)
    p['events']=b.event_stats(arm)
    return r,p,valid_score(r,p)
def fit(name,base,tr,va,ids,mask):
    params=SETTINGS[name]
    gain,spin,loss,angle,weight,rate,along,empty=params
    conf=(1.,weight,1.45,1.3,2,rate)
    def prepare():
        net,pp,opt=make(base,conf)
        net.load_state_dict(candidate('distill')['model'])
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
                init=read(D/'distill.json')['sha'],name=name,plan=sha(D/'events_plan.json')))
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
    tr=EventSet(Samples('train',base),'train',base);va=EventSet(Samples('val',base),'val',base)
    tr.preserve(base);va.preserve(base)
    ids=tr.batches(STEPS2)
    condition=tr.aug_app&(abs(tr.error[:,0])>4.)
    masks=(gpu(np.where(condition,np.sign(tr.error[:,0]),0.)).float(),
           gpu(np.minimum(abs(tr.error[:,0])*.14,2.5)).float())
    first=copy.deepcopy(base)
    first.load_state_dict(candidate('distill')['model'])
    r,p,s=assess2(first,va)
    rec=dict(init=read(D/'distill.json')['sha'],score=s,extra=p,settings=SETTINGS,updates=STEPS2,batch=ids.shape[1],
        draws=hashlib.sha256(numpy(ids).astype('<i8').tobytes()).hexdigest(),at=clock(),
        timing={sp+'_'+x:sha(D/(sp+'_'+x+'.pt'))for sp in ('train','val')for x in ('delay','pressure')},
        bank=sha(D/'bank.pt'),stress={sp:sha(D/(sp+'_stress.pt'))for sp in ('train','val')},
        pairs={sp:sha(D/(sp+'_pairs.pt'))for sp in ('train','val')},
        train=sha(D/'train_refined.pt'),valid=sha(D/'val_refined.pt'),
        code={n:sha(D/n)for n in ['refine_data.py','refine_features.py','loss_examples.py','matched.py','balanced.py','contact_bank.py','stress.py','stress_data.py','distill_data.py','pressure.py','delay.py','events_data.py','events_fit.py']})
    save('events_plan.json',rec)
    print('score before',s,flush=True)
    out=[fit(name,base,tr,va,ids,masks)for name in SETTINGS]
    best=min(out,key=lambda a:a['score'])
    result=dict(chosen=best['name'],step=best['best']['step'],sha=best['head'],
        when=clock(),baseline=WEIGHT,jaw=JAW_HASH,station_ok=unchanged(),
        first=rec['init'],first_score=s,plan=sha(D/'events_plan.json'),
        alternatives={a['name']:dict(head=a['head'],updates=a['updates'],score=a['score'],step=a['best']['step']) for a in out})
    save('events.json',result)
    print('EVENTS',result['chosen'],result['step'],best['score'],flush=True)
if __name__=='__main__':main()
