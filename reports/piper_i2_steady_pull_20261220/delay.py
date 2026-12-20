"""Time-shift one view in training to separate static drawer and normal pull."""
from stress import *
def shifted_views(sp):
    seed=28010 if sp=='train'else 28011
    rng=np.random.default_rng(seed)
    old=[r for r in source(sp) if r['source']==1]
    hist=np.concatenate([r['hist']for r in old]).astype('f')
    vis=torch.cat([r['vis'].reshape(-1,8,2,512)for r in old]).float()
    d=concatenate(old)
    x=fk(d['q'][:,:6])[0]
    k=np.flatnonzero((d['stage']==PULL)&d['ok']&d['valid']&(x[:,1]>95))
    later=np.flatnonzero((d['stage']==EXIT)&(d['rel'][:,3]>=5)&d['ok'])
    early=np.flatnonzero((d['stage']==APP)&(x[:,1]>130)&(x[:,1]<195)&d['ok'])
    give=np.flatnonzero((d['stage']==OPEN)&d['ok'])
    bank=load(D/'bank.pt')[sp]
    out=[]
    def put(h,v,idx,label,mode):
        out.append((h,v,d['q'][idx,:6],d['future'][idx,:6],label,mode))
    def draw(name,n):
        a=bank[name];ix=np.flatnonzero(numpy(a['focus']))
        return a['vis'][rng.choice(ix,n)].float()
    for mode in (0,1,2,3):
        n=len(k);obs=hist[k].copy()
        q=obs[:,-1,:6].astype(float)
        delta=np.c_[rng.normal(1.,15.,n),rng.uniform(-8,7,n),
            rng.uniform(-32,9,n),np.deg2rad(rng.uniform(-4,5,(n,2))),np.deg2rad(rng.uniform(-41,4,n))]
        step=inverse(q,delta)
        step+=inverse(q+step,delta-geom(q,q+step))
        trend=np.c_[rng.uniform(-7,7,n),rng.uniform(-12,4,n),rng.uniform(-10,4,n),
                np.deg2rad(rng.uniform(-5,5,(n,2))),np.deg2rad(rng.uniform(-13,2,n))]
        obs[:,:,:6]+=step[:,None]+inverse(q+step,trend)[:,None]*np.linspace(-1.,0.,8)[None,:,None]
        obs[:,:,6]=rng.uniform(8.2,15.,n)[:,None]+rng.normal(0,.24,(n,8))
        original=vis[k].clone()
        # Match joint history while varying how well the handle follows the hand.
        start=k-d['rel'][k,1]
        lag=np.maximum(start,k-rng.integers(11,52,n))
        assert (d['group'][k]==d['group'][lag]).all()
        held=original.clone()
        held[:,:,1].lerp_(draw('offset',n)[:,:,1],.12*(mode+1))
        if mode==3:
            held[:,:,0].lerp_(vis[lag,:,0],.4)
        put(obs,held,k,1,mode)
        empty=obs.copy()
        empty[:,:,6]=rng.uniform(3.3,5.6,n)[:,None]+rng.normal(0,.18,(n,8))
        free=original.clone()
        if mode<3:free[:,:,0]=vis[lag,:,0]
        elif mode==3:free[:,:,0]=vis[start,:,0]
        # These latent blends are probes, not physically rendered outcomes.
        alt=rng.choice([later,early,give,later][mode],n)
        weight=torch.from_numpy(rng.uniform(.52,.94,(n,1,1)).astype('f'))
        if mode==2:
            idle=draw('miss',n)
            free[:,:,1]=idle[:,:,1].lerp(vis[alt,:,1],.44)
        elif mode==3:
            free[:,:,1]=free[:,:,1].lerp(vis[alt,:,1],weight*.62)
        else:free[:,:,1]=free[:,:,1].lerp(vis[alt,:,1],weight)
        put(empty,free,k,0,mode)
        # Delayed separation. Normal approach and later lift retain their own
        # examples, without using an opening event in the runtime inputs.
        n=len(give);release=hist[give].copy()
        q=release[:,-1,:6].astype(float)
        move=np.c_[rng.normal(0,17,n),rng.uniform(-37,22,n),rng.uniform(-58,7,n),
              np.deg2rad(rng.uniform(-7,8,(n,2))),np.deg2rad(rng.uniform(-49,-10,n))]
        off=inverse(q,move);off+=inverse(q+off,move-geom(q,q+off))
        release[:,:,:6]+=off[:,None]
        release[:,:,6]=rng.uniform(3.,9.,n)[:,None]+np.linspace(0.,1.,8)*rng.uniform(.1,36.,n)[:,None]
        past=rng.choice(k,n)
        im=vis[give].clone()
        im[:,:,0]=vis[(past-d['rel'][past,1]),:,0]
        phase=rng.choice(later,n)
        im[:,:,1]=im[:,:,1].lerp(vis[phase,:,1],.15+.22*mode)
        put(release,im,give,3,mode)
    return out
@torch.inference_mode()
def run(net,layers,sp):
    enc,scale,bias=layers
    lang=inc.cached(3,sp)['feature'][:1,0].cuda()
    groups=shifted_views(sp)
    out=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        a=(1+scale(lang)).reshape(1,1,-1);b=bias(lang).reshape(1,1,-1)
        for h,v,q,f,label,mode in groups:
            lat=[]
            for i in range(0,len(h),128):
                obs=torch.tensor(h[i:i+128],device='cuda',dtype=torch.float32)
                obs[:,:,6]*=.001
                tok=(enc(obs)*a+b).float()
                y=torch.cat([lang[None,None].expand(len(obs),8,1,512),v[i:i+len(obs)].float().cuda(),tok.unsqueeze(-2)],2)
                lat.append(net.temporal_transformer(y.flatten(1,2))[:,-4].float().cpu())
            z=torch.cat(lat)
            assert torch.isfinite(z).all()
            out.append(dict(z=z,q=torch.tensor(h[:,-1,:6]),ref=torch.tensor(q),future=torch.tensor(f),
                code=torch.full((len(h),),label),mode=torch.full((len(h),),mode)))
    g={k:torch.cat([r[k]for r in out])for k in out[0]}
    path=sp+'_delay';pt(path+'.pt',g)
    meta=dict(sha=sha(D/(path+'.pt')),groups=torch.bincount(g['code']).tolist())
    save(path+'.json',meta)
    print(sp,meta,flush=True)
if __name__=='__main__':
    init()
    net=decoder();layers=state_layers()
    for sp in ('train','val'):run(net,layers,sp)
    assert unchanged()
