"""Validation on observed trajectories and specified, separate perturbation probes.
Only the training bank determines the position prior. All cutoffs here are scores, not policy conditions."""
from fit5 import *
from prefix5 import prefix
MM=np.asarray([30.,55.,5.])
def episodes(b):
    return list(phase_episodes(b['ep']))
def forward(net,x):
    with torch.inference_mode():
        d,c,p=decide(*net(torch.from_numpy(np.ascontiguousarray(x,dtype='f'))))
        return d.numpy(),c.numpy(),p.numpy()
def prior_table(net,x):
    y=np.repeat(x,3,0);y[:,49:52]=np.tile(np.eye(3),(len(x),1))
    d,c,p=forward(net,y)
    return d.reshape(-1,3,6),c.reshape(-1,3),p.reshape(-1,3,4)
def autoreg(table,idx,last=0):
    d,c,p=table
    prior=[]
    for j in idx:
        prior.append(last);last=int(c[j,last])
    sl=(idx,np.asarray(prior,int))
    return d[sl],c[sl],p[sl]
def prior_data(b,u):
    # Anchor only at the observed parent open command before pick-up.
    # No future human release or drawer final position appears in the observation.
    assert np.array_equal(u['j'],b['j'])
    assert np.max(abs(u['pose']-b['q'][:,-1]))<.002
    ep=episodes(b)
    y=u['p'][:,6]
    hs=[];start=[]
    for ix in ep:
        i=next(j for j in ix if u['jointview'][j]and y[j]==30)
        h=next(j for j in ix if j<i and j>ix[0] and y[j-1]==5 and y[j]==55)
        hs.append(b['pos'][h]);start.append(i)
    cp=get('center')['fit']
    assert cp['cols']==[1]
    goals=predict(cp,np.asarray(hs))
    return dict(hist=b['prev'],w=b['q'][:,:,6],goal=goals[b['ep']],base=pose(u['core'])-b['pos'],jaw=u['jaw'],vis=u['visual'],
        starts=np.asarray(start),goals=goals)
def feature(x):
    return pack_input(x['hist'],x['w'],x['goal'],x['base'],x['jaw'],np.zeros(len(x['w']),int),x['vis'])
def run_scores(b,x,table):
    report=[];preds=[];ref=[]
    for e,ix in enumerate(episodes(b)):
        h,o,k,intent,l,clear,r,end=b['landmarks'][e]
        idx=ix[ix>x['starts'][e]]
        j=b['j'][idx]
        d,c,v=autoreg(table,idx)
        real=b['valid'][idx]
        a=np.flatnonzero((c==1)&(j<r)&real)
        first=int(j[a[0]])if len(a)else None
        onset=first if first is not None else int(r)
        gap=(j>=onset)&(j<clear)&real
        to_push=(j>=onset)&(j<r-4)&real
        depart=(j>=clear)&(j<min(clear+9,r))&real
        rev=np.flatnonzero((j>=clear)&(c==2)&real)
        push=int(j[rev[0]])if len(rev)else None
        z=d[:,2]
        report.append(dict(n=len(j),first_minus_intent=onset-int(intent),first_minus_release=onset-int(l),opened=first is not None,
          active=first is not None and intent-9<=first<=l and first<clear,
          missed=first is None or first>=clear,early=onset<intent-9,
          actual_when_first=float(b['q'][idx[a[0]],-1,6])if len(a)else None,
          no_reclose=len(a)>0 and bool(gap.any()and np.all(c[gap]==1)),
          before_push=len(a)>0 and bool(to_push.any() and np.all(c[to_push]==1)),
          wait=int(gap.sum()),wait_move=np.linalg.norm(d[gap,:3],axis=1).mean()if gap.any()else None,
          lift_before=int(np.sum(z[gap]>2.)),
          rise_after=z[depart].mean()if depart.any()else None,up=bool(depart.any()and z[depart].mean()>1.),
          push_minus_demo=None if push is None else push-int(r),push=bool(push is not None and abs(push-r)<=12),
          cycle=int(np.sum(np.diff(c)!=0))))
        a0=real&(j<intent-6)
        preds.extend(d[a0,:3]);ref.extend(b['teacher'][idx[a0],:3])
    t={}
    for a in ('opened','active','missed','early','no_reclose','before_push','up','push','lift_before','wait'):
        t[a]=sum(v[a]for v in report)
    for a in ('wait_move','rise_after','first_minus_intent','cycle'):
        y=[v[a] for v in report if v[a]!=None];t[a]=float(np.mean(y))if y else None
    t['carry_rmse']=np.sqrt(np.mean(np.square(np.array(preds)-np.array(ref))))
    t['episodes']=report
    return t
def probe_inputs(b,x):
    panels=[]
    # Pose counterfactuals retain held-out views and frozen outputs.
    for name in ('centered','off','delay','part','open'):
        idx=[];delta=[]
        for e,ix in enumerate(episodes(b)):
            intent=b['landmarks'][e,3]
            k=ix[(abs(b['j'][ix]-intent)<=2)&b['valid'][ix]]
            for j in k:
                if name=='off':
                    vals=[[dx,dy,dz]for dx,dy in [[38,0],[-38,0],[0,42],[0,-42],[48,-34],[-49,37],[42,36],[-47,-35]]for dz in [3,29]]
                else:
                    vals=[[0,0,0],[7,-4,-2],[-6,8,6]]
                    if name in ('delay','part'):vals+=[[44,-22,-15],[-36,34,18]]
                idx.extend([j]*len(vals));delta.extend(vals)
        a=np.asarray(idx);dr=np.array(delta)
        goal=x['goal'][a]
        h=np.tile(goal[:,None,:],(1,3,1));h[:,:,:3]+=dr[:,None,:]
        w=np.full((len(a),8),34.)
        if name=='part':w+=np.linspace(0.,11.,8)
        if name=='open':w[:]=55.
        prev=np.full(len(a),int(name in ('delay','part','open')),int)
        feat=pack_input(h,w,goal,x['base'][a],x['jaw'][a],prev,x['vis'][a])
        panels.append((name,feat,dr))
    return panels
def stress(net,panels):
    res={}
    for name,x,dr in panels:
        d,c,p=forward(net,x)
        speed=np.linalg.norm(d[:,:3],axis=1)
        v=dict(n=len(x),open=np.mean(c==1),wrong5=np.mean(c==2),move=np.mean(speed),p95=np.percentile(speed,95),
             dz=np.mean(d[:,2]),up=np.mean(d[:,2]>1.),phase_depart=np.mean(p.argmax(1)==2))
        if name=='off':
            score=-np.sum(d[:,:2]*dr[:,:2],1)/np.linalg.norm(dr[:,:2],axis=1)
            v.update(correct=np.mean(score>0.),progress=score.mean(),regress=np.mean(score<0.),press=np.mean(d[dr[:,2]==3,2]<-1.))
        res[name]=v
    return res
def criteria(u,t):
    return float(
      3*u['active']+3*u['no_reclose']+u['before_push']+u['up']+.5*u['push']-5*u['missed']-4*u['early']
      -10*u['lift_before']/max(1,u['wait'])-u['carry_rmse']-1.25*(u['wait_move']if u['wait_move']!=None else 10.)
      +10*t['centered']['open']-2*t['centered']['move']
      +12*t['off']['correct']-9*t['off']['open']-4*t['off']['press']
      +9*t['delay']['open']-2*t['delay']['p95']-2*t['part']['move']+5*t['part']['open']
      +6*t['open']['up']+2*t['open']['open'])
def grade(tag,j,b,x,feat,probes,loader=load_net):
    m=loader(tag,j)
    u=run_scores(b,x,prior_table(m,feat))
    t=stress(m,probes)
    return dict(name=tag,step=j,score=criteria(u,t),observed=u,probes=t,sha=sha(model_file(tag,j)))
def brief(row):
    u=row['observed'];t=row['probes']
    return [row['name'],row['step'],round(row['score'],1),[u[k]for k in ('active','no_reclose','before_push','up','push','missed','early','lift_before','wait')],np.round([u['carry_rmse'],u['wait_move']or 0.,
         t['centered']['open'],t['off']['correct'],t['off']['open'],t['delay']['open'],t['delay']['p95'],t['part']['open'],t['part']['move'],t['open']['up']],3).tolist()]
def evaluate(sp,tags,output,loader=load_net):
    init();audit_pre()
    b=bank(sp);u=prefix(sp);x=prior_data(b,u);feat=feature(x);panels=probe_inputs(b,x)
    res=[]
    if sp=='test':assert tags==[(get('choice')['tag'],get('choice')['step'])]
    for tag,j in tags:
        v=grade(tag,j,b,x,feat,panels,loader)
        res.append(v)
    res=sorted(res,key=lambda a:-a['score'])
    for v in res[:6]:emit(*brief(v))
    out(output,dict(sp=sp,prior=sha(D/'center.json'),split=get('place_'+sp)['private'],prefix=get('prefix_'+sp)['private'],rows=res))
if __name__=='__main__':evaluate('val',[(tag,j)for tag in ('clone','delay','center','nudge')for j in range(300,2401,300)],'board')
