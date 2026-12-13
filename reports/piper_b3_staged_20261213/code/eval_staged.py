"""Evaluation only. No imports from the live controller, and no actuation."""
from stages_lab import *
from train_staged import encode, forward
from score5 import common

def median(z):
    return round(float(np.median(z)),5) if len(z) else None

def episodes(ds,split):
    cache=common.Cache(OLD/'cache')
    return [dict(marker=ds.markers[e['j']],ids=e['bases'],q=ds.state[e['bases']].astype(float),
                 images=lambda j,e=e:cache.history(e,j),obs=ds.inputs[e['bases']].copy()) for e in cache.episodes(split)]

def inputs(ep):
    return np.stack([ep['images'](i) for i in ep['ids']])

def prep(data,front,post,field=False):
    # All image times are observed. Precompute only stateless parts, never ground-truth decisions.
    for e in data:
        ix=e['ids']
        assert np.all(e['obs'][:,:6]==0)
        f=[];j=[];c=[]
        chunk=1 if field else 24
        for k in range(0,len(ix),chunk):
            rgb=np.stack([e['images'](i) for i in ix[k:k+chunk]])
            with torch.no_grad():
                cond=encode(front,rgb)
                out,z=forward(front,cond,torch.as_tensor(e['obs'][k:k+chunk],device='cuda',dtype=torch.float32))
                f.append((out*front.command_scale[:6]).cpu().numpy().astype(float))
                j.append(z.argmax(-1).cpu().numpy())
                c.append(encode(post,rgb))
        e.update(front=np.concatenate(f),jaw=np.concatenate(j),cond=torch.cat(c),pos={int(v):i for i,v in enumerate(ix)})
    return data

def load_branch(net,g,epoch):
    path=D/g/f'ema_{epoch:03d}.pt'
    assert T.file_hash(path)==read(D/g/'complete.json')['hashes'][path.name]
    ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['epoch']==epoch and ck['updates']==epoch*321 and ck['group']==g
    assert ck['config']['train_code']==T.file_hash(D/'train_staged.py')
    head=torch.nn.ModuleDict({'field':net.field,'gripper':net.gripper})
    head.load_state_dict(ck['ema'],strict=True)
    net.eval()

@torch.no_grad()
def predict_lanes(data,net,mode='staged',field=False):
    lanes=[]
    for e in data:
        for offset in range(1 if field else 8):
            ix=e['ids']
            ii=ix if field else ix[(ix-ix[0])%8==offset]
            lanes.append(dict(e=e,offset=offset,ids=ii,prior=[],after=False,blocks=[]))
    for step in range(max(len(l['ids']) for l in lanes)):
        todo=[]
        for lane in lanes:
            if step>=len(lane['ids']):continue
            i=int(lane['ids'][step])
            e=lane['e']
            slot=e['pos'][i]
            if step and i!=lane['ids'][step-1]+8:
                lane.update(after=False,prior=[])
            post=(mode=='p0' or (mode=='staged' and lane['after']))
            if not post:
                y=e['jaw'][slot]
                lane['blocks'].append((i,e['front'][slot],y,False))
                mask=(y==1)|(y==2)
                lane['prior'].extend(mask.tolist())
                lane['after']=lane['after'] or bool(mask.any())
            else:
                x=e['obs'][slot].copy()
                x[:4]=memory(lane['prior'])
                todo.append((lane,i,x,e['cond'][slot]))
        for b in range(0,len(todo),1 if field else 64):
            group=todo[b:b+(1 if field else 64)]
            x=torch.as_tensor(np.stack([v[2] for v in group]),device='cuda',dtype=torch.float32)
            cond=torch.stack([v[3] for v in group])
            pred,logits=forward(net,cond,x)
            rel=(pred*net.command_scale[:6]).cpu().numpy().astype(float)
            y=logits.argmax(-1).cpu().numpy()
            assert np.isfinite(rel).all()
            for j,(lane,i,_,_) in enumerate(group):
                lane['blocks'].append((i,rel[j],y[j],True))
                lane['prior'].extend(((y[j]==1)|(y[j]==2)).tolist())
    return lanes

def evaluate_lane(l,ds,axis):
    m=l['e']['marker']
    a,b,c,h,r=m['start'],m['stop'],m['close'],m['hold'],m['release']
    ids=np.array([row[0] for row in l['blocks']])
    post=np.array([row[3] for row in l['blocks']])
    pred=np.stack([row[1] for row in l['blocks']])
    classes=np.stack([row[2] for row in l['blocks']])
    assert np.array_equal(ids,l['ids'])
    q=ds.state[ids,:6].astype(float)
    origin,rot=geom.fk(q)
    xyz,R=geom.compose(q[:,None],pred)
    goal=geom.fk(ds.command[ids+7,:6].astype(float))[0]
    ends=np.minimum(ids+8,b-1)
    measured,mrot=geom.fk(ds.state[ends,:6].astype(float))
    valid8=(ids+8<b)&(~ds.gap[ids[:,None]+np.arange(8)].any(1))
    error=np.linalg.norm(xyz[:,-1]-measured,axis=1)
    cmd_err=np.linalg.norm(xyz[:,-1]-goal,axis=1)
    close=(classes==1)|(classes==2)
    decoded=np.full(b-a,-1)
    decoded[(ids-a)[:,None]+np.arange(8)]=close.astype(int)
    valid=(decoded>=0)&ds.valid[a:b]
    span=common.spans((decoded==1)&valid,ds.gap[a:b],3)
    pc=span[0][0] if span else None
    releases=common.spans((decoded==0)&valid&(np.arange(b-a)>=(pc+3 if pc is not None else b)),ds.gap[a:b],3)
    pr=releases[0][0] if releases else None
    def timing(t,true):
        ok=valid[true-a:true-a+3].all() and not ds.gap[true-a:true-a+2].any()
        return [int(ok and t is not None and abs(t+a-true)<=8),int(ok)]
    reopen=np.flatnonzero(valid[:-1]&valid[1:]&~ds.gap[a:b-1]&(decoded[:-1]==1)&(decoded[1:]==0))+a+1
    re=int(np.any((reopen>=c-8)&(reopen<r-8)))
    holding=slice(h-a,m['pull50']-a+1)
    stay=int(valid[holding].any() and np.all(decoded[holding][valid[holding]]==1))
    gt=(measured-origin)@axis
    y=(xyz[:,-1]-origin)@axis
    vis=ds.valid[ids[:,None]+np.arange(8)].all(1)
    init=(ids>=h)&(ids<m['pull10'])&(gt[:,0]>5)&valid8&vis
    eligible=(ids>=h)&(ids+8<=r)&(gt[:,0]>5)&valid8&vis
    hit=(y[:,0]>5)&close.all(1)
    pairs=eligible[:-1]&eligible[1:]&(ids[:-1]<m['pull50'])&(np.diff(ids)==8)
    def count(mask,ok):return [int((mask&ok).sum()),int(mask.sum())]
    approach=(ids+8<=c)&valid8
    align=approach&(ids>=m['align'])
    lateral=approach&(abs(gt[:,1])>2)
    # Integrate the predicted 8th-step local transforms for four adjacent chunks.
    # Camera, feedback and later conditions stay recorded. This is a drift proxy.
    drift=[];side=[];angle=[];early=[];cum=[];holder=[]
    when=np.flatnonzero(post[1:]&~post[:-1]&(np.diff(ids)==8))+1
    jumps=[float(np.linalg.norm(xyz[z,0]-xyz[z-1,-1])) for z in when]
    delta_R=geom._exp(pred[:,-1,3:])
    for j in range(len(ids)-3):
        if ids[j+3]!=ids[j]+24 or not valid8[j:j+4].all():continue
        first,last=ids[j],ids[j]+32
        if not (last<=c or c<=first and last<=r):continue
        x=origin[j].copy()
        W=rot[j].copy()
        for k in range(j,j+4):
            x+=W@pred[k,-1,:3]
            W=W@delta_R[k]
        target=measured[j+3]
        d=(x-target)@axis
        if last<=c:
            early.append(float(np.linalg.norm(d)))
        else:
            drift.append(float(np.linalg.norm(d)))
            side.append(abs(float(d[1])))
            angle.append(float(geom.rotation_deg(W,mrot[j+3])))
            cum.append(float(d[0]))
            if post[j:j+4].all():holder.append(float(np.linalg.norm(d)))
    def sample(mask,arr):return arr[mask].tolist()
    return dict(rank=m['rank'],offset=l['offset'],blocks=len(ids),post_blocks=int(post.sum()),
          close=timing(pc,c),release=timing(pr,r),hold=[stay,1],reopen=[re,1],
          early=[int(np.any(valid[:max(0,c-a-15)]&(decoded[:max(0,c-a-15)]==1))),1],
          direction=count(lateral,gt[:,1]*y[:,1]>0),init=count(init,hit),pair=count(pairs,hit[:-1]&hit[1:]),
          abs_align=sample(align,error),approach=sample(approach,error),
          arm8=sample(valid8&(ids>=c)&(ids+8<=r),error),
          cmd8=sample(valid8&(ids>=c)&(ids+8<=r),cmd_err),
          handoff=jumps,drift32=drift,lateral32=side,angle32=angle,axial_signed32=cum,approach32=early,post32=holder)

RATES=['close','release','hold','reopen','early','direction','init','pair']
METRICS=['abs_align','approach','arm8','cmd8','handoff','drift32','lateral32','angle32','axial_signed32','approach32','post32']

def risk(s):
    def frac(k):return s[k][0]/max(1,s[k][1])
    return round(sum(w*(1-frac(k)) for k,w in [('direction',2),('hold',3),('pair',3),('init',2),('close',2),('release',2)])
                 +s['abs_align']/15+2*frac('reopen')+s['drift32']/30+s['handoff']/25,7)

def evaluate(data,ds,net,g,epoch):
    mode='front' if g=='J35' else ('p0' if g=='P10' else 'staged')
    if g in GROUPS:load_branch(net,g,epoch)
    axis=direction(ds)[0]
    mat=np.array([[axis[0],-axis[1],0],[axis[1],axis[0],0],[0,0,1]])
    lanes=predict_lanes(data,net,mode)
    per=[evaluate_lane(l,ds,mat) for l in lanes]
    assert len(per)==64
    eps=[]
    for rank in sorted(set(v['rank'] for v in per)):
        rows=[v for v in per if v['rank']==rank]
        assert len(rows)==8
        ep=dict(rank=rank,blocks=sum(z['blocks'] for z in rows),post=sum(z['post_blocks'] for z in rows))
        for k in RATES:ep[k]=np.sum([v[k] for v in rows],0).tolist()
        for k in METRICS:
            vals=sum([v[k] for v in rows],[])
            ep[k]=round(float(np.mean(vals)),6) if vals else None
            ep[k+'_n']=len(vals)
        eps.append(ep)
    summary={k:np.sum([r[k] for r in eps],0).tolist() for k in RATES}
    for k in METRICS:
        summary[k]=median([r[k] for r in eps if r[k] is not None])
        summary[k+'_n']=sum(r[k+'_n'] for r in eps)
    assert len(eps)==8 and sum(r['blocks'] for r in eps)==sum(len(e['ids']) for e in data)
    return dict(group=g,epoch=epoch,summary=summary,episodes=eps,at=T.stamp(),
                risk=risk(summary) if g in GROUPS else None)
