"""Perturb only offline eight-frame histories. The MLR+IFA encoder stays frozen."""
from segments import *
from latent import state_layers

def concatenate(rows):
    def block(name):return np.concatenate([a[name]for a in rows])
    group=np.concatenate([np.full(len(a['q']),a['group'])for a in rows])
    src=np.concatenate([np.full(len(a['q']),a['source'])for a in rows])
    offsets=[]
    for a in rows:
        j=a['j'];c=a['marks']
        if c:
            idx0,h,o,clear,pos,pull=c
            loc=np.stack([j-idx0,j-h,j-o,j-clear,j-pull],axis=1)
        else:loc=np.full((len(j),5),9999)
        offsets.append(loc)
    return dict(group=group,src=src,stage=block('tag'),q=block('q'),ok=block('ok'),valid=block('valid'),
                future=block('future'),rel=np.concatenate(offsets),z=torch.cat([r['z']for r in rows]))

def shifted(obs,tag,k,rng):
    n=len(obs)
    h=obs.astype(np.float64).copy()
    sign=1 if k%2==1 else -1
    # Both sides are sampled, including wrist rotation with little TCP shift.
    dx=rng.uniform(4,30,n)*sign
    dy=rng.uniform(-8,8,n)
    dz=rng.uniform(-19,14,n)
    roll=rng.uniform(-28,19,n)
    if k in [3,4]:
        roll=rng.uniform(-45,-9,n)
        dz=rng.uniform(-38,5,n)
        dx=rng.uniform(0,38,n)*sign
    if k in [5,6]:
        dx=rng.uniform(3,19,n)*sign
        dz=rng.uniform(-9,9,n)
        roll=rng.uniform(-20,22,n)
    v=np.stack([dx,dy,dz,np.deg2rad(rng.uniform(-5,5,n)),np.deg2rad(rng.uniform(-5,5,n)),np.deg2rad(roll)],axis=1)
    orig=h[:,-1,:6].copy()
    dq=inverse(orig,v)
    dq+=inverse(orig+dq,v-geom(orig,orig+dq))
    h[:,:,:6]+=dq[:,None]
    if k in (3,4,5,6):
        # Gradually vary arm feedback over the eight-frame context.
        slope=rng.uniform([-10,-5,-8],[10,5,6],(n,3))
        trend=inverse(orig+dq,np.c_[slope,np.zeros_like(slope)])
        h[:,:,:6]+=np.linspace(-1.,0,8)[None,:,None]*trend[:,None]
    mod=tag.copy()
    if k in (3,4,5,6):
        pull=(tag==PULL)
        h[pull,:,6]=rng.uniform(8.,15.,int(pull.sum()))[:,None]
        start=tag==CLOSE
        if k>=5:h[start,:,6]=rng.uniform(37.,55.,int(start.sum()))[:,None]
        op=tag==OPEN
        if op.any():
            begin=rng.uniform(8,15,int(op.sum()))
            v0=rng.uniform(0,13,int(op.sum()))
            h[op,:,6]=begin[:,None]+np.linspace(0,1,8)[None,:]*v0[:,None]
    if k==7:
        # A synthetic unloading history derived from an in-contact frame.
        # No measured task success or force is inferred from this substitution.
        h[:,:,:6]=obs[:,:,:6]+.3*dq[:,None]
        h[:,:,6]=rng.uniform(8,14,n)[:,None]+np.r_[np.zeros(4),np.linspace(0,1,4)][None,:]*(-5.)
        h[:,-2:,6]=rng.uniform(3.5,6.1,(n,2))
        mod[:]=FREE
    return h.astype('f'),mod

@torch.inference_mode()
def build(sp,net,layers):
    rng=np.random.default_rng({'train':144009,'val':144019,'test':144029}[sp])
    chunks=source(sp)
    d=concatenate(chunks)
    hist=np.concatenate([a['hist']for a in chunks]).astype('f')
    assert np.max(abs(hist[:,-1]-d['q']))<1.e-4
    # Images are frozen. Reconstruct exactly the same four input tokens
    # (language, external, wrist, state) for each of eight steps.
    pack=inc.cached(3,sp) if sp!='test' else load(PRE/'heldout_inputs.pt')
    feature=pack['feature']
    language=feature[:1,0].cuda()
    n=len(pack['index'])
    assert n==int(np.sum(d['src']==0))
    vis=feature[pack['index']][:,:,1:3].half()
    if sp!='test':
        vis=torch.cat([vis]+[a['vis'].reshape(-1,8,2,512).half() for a in chunks if a['source']>0])
    assert vis.shape==(len(hist),8,2,512)
    enc,scale,shift=layers
    with torch.autocast('cuda',dtype=torch.bfloat16):
        gain=(1+scale(language)).reshape(1,1,-1);bias=shift(language).reshape(1,1,-1)
    def process(ix,h,alter):
        z=[]
        for i in range(0,len(ix),128):
            idx=ix[i:i+128]
            v=vis[idx].cuda().float()
            if alter:
                # Modest wrist feature interpolation with a previous observation
                # in the same segment. Deliberately not a rendering of a new pose.
                prior=np.maximum(idx-rng.integers(1,6,len(idx)),0)
                use=(d['group'][idx]==d['group'][prior])&(d['stage'][idx]==d['stage'][prior])
                prior=np.where(use,prior,idx)
                v[:,:,1].lerp_(vis[prior,:,1].cuda().float(),.28)
            q=torch.tensor(h[i:i+128],dtype=torch.float32,device='cuda')
            q[:,:,6]*=.001
            with torch.autocast('cuda',dtype=torch.bfloat16):
                obs=(enc(q)*gain+bias).float()
                seq=torch.cat([language[None,None].expand(len(q),8,1,512),v,obs.unsqueeze(-2)],2)
                out=net.temporal_transformer(seq.flatten(1,2))[:,-4].float()
            z.append(out.cpu())
        return torch.cat(z)
    parity=[]
    for indices in [np.arange(min(n,128)),np.flatnonzero(d['src']==1)[:128]]:
        if len(indices)==0:continue
        zz=process(indices,hist[indices],False)
        old=d['z'][indices]
        err=float((zz-old).abs().max());cos=float(F.cosine_similarity(zz,old).mean())
        parity.append([err,cos])
        print('feature parity',sp,len(indices),err,cos,flush=True)
        assert cos>.998
    # Only unaltered windows serve as the historical control.
    parts=[dict(index=np.arange(len(hist)),kind=np.zeros(len(hist),np.int64),q=d['q'],z=d['z'],stage=d['stage'])]
    allowed=d['ok']&d['valid']
    for k in range(1,8):
        use=np.isin(d['stage'],[CLOSE,PULL,OPEN,EXIT])
        if k==7:use=(d['stage']==PULL)&(d['q'][:,6]<19)
        ids=np.flatnonzero(use&allowed)
        h,t=shifted(hist[ids],d['stage'][ids],k,rng)
        z=process(ids,h,k in [4,6])
        assert torch.isfinite(z).all()
        parts.append(dict(index=ids,kind=np.full(len(ids),k),q=h[:,-1],z=z,stage=t))
    def merge(name):return np.concatenate([a[name]for a in parts])
    order=merge('index')
    record={k:torch.from_numpy(arr[order])for k,arr in d.items()if k not in ('z','q','stage')}
    record.update(z=torch.cat([a['z']for a in parts]),q=torch.tensor(merge('q')),
            stage=torch.tensor(merge('stage')),kind=torch.tensor(merge('kind')),
            row=torch.tensor(order),reference=torch.tensor(d['q'][order]),n=len(hist))
    path=sp+'_rail.pt'
    pt(path,record)
    report=dict(split=sp,sha=sha(D/path),n=len(hist),total=len(order),parity=parity,counts=np.bincount(merge('kind')),
        natural=[np.bincount(d['stage'][d['src']==a],minlength=7)for a in [0,1,2]],
        ok=int(np.sum(allowed)),peak_mib=torch.cuda.max_memory_reserved()//1048576)
    save(sp+'_rail.json',report)
    print(sp,report,flush=True)
if __name__=='__main__':
    init()
    net=decoder()
    layers=state_layers()
    for sp in sys.argv[1:]:
        assert sp in ['train','val','test']
        if sp=='test':assert (D/'selected.json').exists()
        build(sp,net,layers)
    assert unchanged()
