"""Generate supervised counterfactuals from the current demonstration split only.
Each row appears within one episode. Images are real observations, q variants
simulate slower, lower or mismatched feedback. No synthetic frame is claimed as a new trial.
"""
from recode import *
from jaw_replay import Replay,blank,Demonstrations
NAMES=['short','low','stall','closing_short','image_early','grasp','grasp_shift']
def variants(b,rng,n=32):
    actual=b['q']
    pp=pos(actual[:,-1,:6]);valid=b['valid']
    ids=[];states=[];kind=[];owners=[]
    for ep_id,e in enumerate(b['episodes']):
        k,edge,r=e.values()
        close=edge[0];c=k[np.searchsorted(r,close)]
        pre=k[(r<close-3)&valid[k]&(pp[k,1]<=pp[c,1]-18)&(pp[k,1]>pp[c,1]-83)]
        ready=k[(r>=close+2)&(r<close+8)&valid[k]]
        if not len(pre)or not len(ready):continue
        for t,key in enumerate(NAMES):
            # Episodes contribute equally, including naturally short and deep grasps.
            i=rng.choice(pre if t<5 else ready,n)
            g=rng.choice(ready,n)
            q=actual[i].copy()
            ref=actual[g].copy()
            if key in ['stall','closing_short','image_early']:q=ref
            if key in ['low','stall','closing_short']:
                # Preserve the shallower camera view, reduce height, and vary lateral/roll offsets.
                target=np.c_[pp[i,0]+rng.uniform(-19,19,n),pp[i,1]+rng.uniform(-4,4,n),
                             np.minimum(pp[i,2],pp[g,2])+rng.uniform(-7,6,n)]
                rot=np.deg2rad(rng.uniform(-1.,1.,(n,3))*[6.,7.,13.])
                q[:,:,:6]+=inverse(q[:,-1,:6],target-pos(q[:,-1,:6]),rot)[:,None]
            if key=='grasp_shift':
                delta=rng.uniform(-1.,1.,(n,3))*[12.,10.,5.]
                rot=np.deg2rad(rng.uniform(-1.,1.,(n,3))*[3.,4.,7.])
                q[:,:,:6]+=inverse(q[:,-1,:6],delta,rot)[:,None]
            if key in ['low','stall','closing_short','grasp_shift']:
                alpha=rng.uniform(.04,.9 if key=='low' else .45,(n,1,1))
                q[:,:,:6]=q[:,-1:,:6]+alpha*(q[:,:,:6]-q[:,-1:,:6])
            width=rng.uniform(50.,61.,(n,1))+rng.normal(0,.25,(n,8))
            if key=='closing_short':
                length=rng.uniform(.1,1.4,(n,1))
                rem=rng.uniform(4.8,48.,(n,1))
                width=rem+(width-rem)*np.minimum(np.linspace(1.,0.,8)/length,1.)
            q[:,:,6]=width*.001
            ids.append(i);states.append(q);kind.extend([t]*n);owners.extend([ep_id]*n)
    idx=np.concatenate(ids);q=np.concatenate(states)
    assert valid[idx].all()and (np.isin(b['aux'][idx],[0,1,2])).all()
    return idx,q,np.asarray(kind),np.asarray(owners)
def summary(logits,kind,change=None):
    z=logits[:,0]-logits[:,1:].amax(1)
    if change is not None:z=z+change
    z=arr(z)if z.is_cuda else z.cpu().detach().numpy()
    return {k:dict(n=int(sum(kind==i)),close=int((z[kind==i]>=0).sum()),
        margin=np.percentile(z[kind==i],[5,50,95,100]).round(3))for i,k in enumerate(NAMES)}
@torch.no_grad()
def build(b,tr,replay):
    sp=b['sp']
    tok=Tokens(b)
    err=verify(b,tr,tok)
    rng=np.random.default_rng(dict(train=6017,val=7103,test=8911)[sp])
    ids,q,kind,owner=variants(b,rng,48 if sp=='train'else 64)
    xx=[];rr=[];sf=[]
    with torch.jit.optimized_execution(False):
        for a in range(0,len(ids),128):
            sl=slice(a,a+128);j=ids[sl]
            x,f=tr.rebuild(b['x'][0,j],b['stage'][0,j],q[sl],tok[j])
            _,p,r=replay.teacher(go(x),go(f),go(b['t'][j]),blank(len(j)))
            xx.append(x);rr.append(r.cpu());sf.append(f)
    x=torch.cat(xx);raw=torch.cat(rr)
    assert torch.isfinite(x).all()and torch.isfinite(raw).all()
    synth=dict(x=x,raw=raw,stage=torch.cat(sf),kind=torch.from_numpy(kind),ix=torch.from_numpy(ids),
               episode=torch.from_numpy(owner))
    info=dict(split=sp,episodes=len(set(owner)),n=len(q),source_index=digest(ids),state=digest(q),parity=err,
              a23=summary(raw,kind),private_sha=pack(sp+'_probe.pt',synth))
    print(sp,json.dumps(info,default=py),flush=True)
    save(sp+'_probe.json',info)
    return info
if __name__=='__main__':
    seed();audit()
    tr=Trunk()
    r=Replay()
    for sp in sys.argv[1:]:
        b=demo(sp);build(b,tr,r)
        if sp=='train':
            v,goal,s,logits,stage=Demonstrations(b).run(r,with_logits=True)
            assert v==read(D/'a23_reference.json')['train']
            snap=dict(goal=torch.from_numpy(goal),state=torch.from_numpy(s),logits=torch.from_numpy(logits),route=torch.from_numpy(stage))
            save('train_context.json',dict(hash=pack('train_context.pt',snap),source=b['desc']))
        del b
    print('PASS',torch.cuda.max_memory_reserved()/2**20)
