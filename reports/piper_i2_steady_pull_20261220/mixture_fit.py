"""Select among motion-distilled models only on held-out demo and archive groups."""
from objective_pull import *
from mixture_data import Mixture
from freeze_pull import candidate
# Lateral gain, pose retention, unloading weight, transverse emphasis,
# anchoring, learning rate, axial emphasis. Same sample schedule in each run.
SETTINGS={'parallel':(.175,.26,2.1,2.8,3.25,.000022,1.45,1.45,3.4,1.5,1.8,1.25),
          'coherent':(.175,.21,1.8,2.9,3.2,.000029,1.70,1.75,3.05,1.25,3.4,2.6),
          'converge':(.182,.19,1.9,3.15,2.95,.000034,1.5,1.6,3.5,.90,5.,4.45)}
STEPS2=2040
STEP2=120
def objective(head,b,goal,ix,params,conf,masks):
    orig,stats=cost(head,b,goal,ix,conf)
    p,m,teacher,side,weight,lr,force,empty,mapping,regress,cross,transfer=params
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
    conflicted=b.conflict[ix]
    row+=empty*(h(x)+h(y)+h(z))*conflicted
    row+=1.6*h(F.relu(-y-.6))*(t==CLOSE)
    row+=.65*alignment+.25*tilt+.68*h(F.relu(z-.45))*(t==PULL)
    # Pure training loss. The inference head returns the same seven outputs.
    prev,obs,low,high,negative,positive=b.sim[ix].unbind(1)
    adj=torch.maximum(low,torch.minimum(high,v-prev))
    executed=prev+adj*torch.where(adj<0,negative,positive)
    tgt=executed-obs
    err_map=(b.j[ix]@tgt[:,:,None]).squeeze(-1)
    u,w,r=err_map[:,:3].unbind(1)
    horizontal=h(u)+h(r)+.4*h(F.relu(abs(r)-1.))
    keep=h(F.relu(2.95+w))*pull
    settle=h(F.relu(-w-.24))*((t==OPEN)|(t==CLOSE))
    row+=mapping*(.85*horizontal+.46*keep+.6*settle)*b.match[ix]+.72*steer
    row+=.5*h(F.relu(z-.3))*(t==PULL)+.2*h(F.relu(-y-.4))*(t==CLOSE)
    # Match the existing joint distribution at unmodified later observations.
    # Regularize every axis and give all-axis peak drift a separate loss.
    late=(t==LATE)
    diff=v-b.anchor[ix]
    jerr=h(diff*218.)
    preserve=.8*jerr.mean(1)+.31*jerr.amax(1)+.45*h(err[:,:3]*1.7).mean(1)
    row+=regress*preserve*late
    row+=.38*regress*preserve*b.native_anchor[ix]
    current=(b.j[ix]@(v-b.recent[ix])[:,:,None]).squeeze(-1)
    row+=.82*h(current[:,:3]).mean(1)*((t==PULL)|(t==CLOSE)|(t==OPEN))
    # Contact modes can disagree despite a low loss at the maximal logit.
    # Supervise position and orientation with detached weights for all modes.
    branch=(mu[:,:,:6]*b.u-goal[0][ix][:,None,:])@b.j[ix].transpose(1,2)
    a1=branch[:,:,0]+goal[1][ix,0,None]
    a3=branch[:,:,2]+goal[1][ix,2,None]
    imp=(l.detach()/1.8).softmax(-1)
    shape=h(a1*1.55)+h(a3*1.55)+.26*h(branch[:,:,3:]*60.).mean(-1)
    agree=.7*h((a1-x.detach()[:,None])*1.15)+.7*h((a3-z.detach()[:,None])*1.15)
    extra=((shape+agree)*(.73*imp+.27/imp.shape[1])).sum(1)
    row+=cross*extra*((t==PULL)|(t==CLOSE)|(t==OPEN))
    # Future measured motion from old historical contexts is a secondary
    # teacher. Preserve the much faster demonstration distribution as well.
    error=h((v-b.truth[ix])*105.)
    row+=transfer*(.48*error.mean(1)+.62*error[:,3])*b.earlier[ix]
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
    view=p['views']
    vision=.35*view['cube']['dev']+.28*view['mistake']['mean']+.31*view['release']['mean']+1.72*(1.-view['held']['clean'])
    mapped=p['commands']
    projection=0.
    for domain,weight in (('logged',.70),('augmented',.30)):
        start=mapped[domain+'_start'];carry=mapped[domain+'_travel'];end=mapped[domain+'_exit']
        projection+=weight*(1.25*(carry['x']+carry['z'])+2.4*(1.-carry['straight'])+
              1.8*(carry['down']+carry['up'])+.75*(1-carry['out'])+
              .44*(start['x']+start['z']+start['drag'])+.37*(end['x']+end['z']+end['drag']))
    keep=p['retention']
    later=.69*keep['mean']+1.5*keep['worst_axis']+.32*keep['p90']+.6*keep['j4_p95']+.35*view['cube']['dev']
    a=p['components']
    uncertain=.58*a['expected']+.38*(a['joint_x']+a['joint_z'])+1.4*a['risk']+.3*a['near_sum']+1.2*a['near_risk']
    uncertain+=.22*a['later_deg']+.4*a['j4_deg']
    return float(criterion(r)+uncertain+later+projection+vision+contact+paired_cost+.4*difficult+stability+1.6*(2-p['positive']['correct']-p['negative']['correct'])+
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
    p['views']=b.view_scores(arm)
    p['commands']=b.transfer(head)
    p['retention']=b.later(head)
    p['components']=b.mixture_metrics(head)
    return r,p,valid_score(r,p)
def fit(name,base,tr,va,ids,mask):
    params=SETTINGS[name]
    gain,spin,loss,angle,weight,rate,along,empty,mapping,regress,cross,transfer=params
    conf=(1.,weight,1.45,1.3,2,rate)
    def prepare():
        net,pp,opt=make(base,conf)
        net.load_state_dict(candidate('retention')['model'])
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
                init=read(D/'retention.json')['sha'],name=name,plan=sha(D/'mixture_plan.json')))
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
    tr=Mixture(Samples('train',base),'train',base);va=Mixture(Samples('val',base),'val',base)
    tr.preserve(base);va.preserve(base)
    ids=tr.batches(STEPS2)
    condition=tr.aug_app&(abs(tr.error[:,0])>4.)
    masks=(gpu(np.where(condition,np.sign(tr.error[:,0]),0.)).float(),
           gpu(np.minimum(abs(tr.error[:,0])*.14,2.5)).float())
    first=copy.deepcopy(base)
    first.load_state_dict(candidate('retention')['model'])
    r,p,s=assess2(first,va)
    rec=dict(init=read(D/'retention.json')['sha'],score=s,extra=p,settings=SETTINGS,updates=STEPS2,batch=ids.shape[1],
        draws=hashlib.sha256(numpy(ids).astype('<i8').tobytes()).hexdigest(),at=clock(),
        timing={sp+'_'+x:sha(D/(sp+'_'+x+'.pt'))for sp in ('train','val')for x in ('delay','pressure')},
        visuals={s:sha(D/(s+'_contrast.pt')) for s in ('train','val')},station_math=[tr.control_sanity,va.control_sanity],bank=sha(D/'bank.pt'),stress={sp:sha(D/(sp+'_stress.pt'))for sp in ('train','val')},
        pairs={sp:sha(D/(sp+'_pairs.pt'))for sp in ('train','val')},
        train=sha(D/'train_refined.pt'),valid=sha(D/'val_refined.pt'),
        code={n:sha(D/n)for n in ['refine_data.py','refine_features.py','loss_examples.py','matched.py','balanced.py','contact_bank.py','stress.py','stress_data.py','distill_data.py','pressure.py','delay.py','events_data.py','contrast_views.py','views_data.py','actuation_data.py','retention_data.py','mixture_data.py','mixture_fit.py']})
    save('mixture_plan.json',rec)
    print('score before',s,flush=True)
    out=[fit(name,base,tr,va,ids,masks)for name in SETTINGS]
    best=min(out,key=lambda a:a['score'])
    result=dict(chosen=best['name'],step=best['best']['step'],sha=best['head'],
        when=clock(),baseline=WEIGHT,jaw=JAW_HASH,station_ok=unchanged(),
        first=rec['init'],first_score=s,plan=sha(D/'mixture_plan.json'),
        alternatives={a['name']:dict(head=a['head'],updates=a['updates'],score=a['score'],step=a['best']['step']) for a in out})
    save('mixture.json',result)
    print('MIXTURE',result['chosen'],result['step'],best['score'],flush=True)
if __name__=='__main__':main()
