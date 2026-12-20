"""Combine prior I2 contexts with successful reference displacements. Offline only."""
from matched import *
def contexts(sp):
    assert sha(D/'bank.pt')==read(D/'bank.json')['sha']
    bank=load(D/'bank.pt')[sp]
    rng=np.random.default_rng(841219 if sp=='train'else 53371)
    old=[b for b in source(sp) if b['source']==1]
    d=concatenate(old)
    h=np.concatenate([a['hist']for a in old])
    vis=torch.cat([a['vis'].reshape(-1,8,2,512)for a in old]).float()
    x=fk(d['q'][:,:6])[0]
    def pool(stage):return np.flatnonzero((d['stage']==stage)&d['ok']&d['valid'])
    pull=pool(PULL);pull=pull[x[pull,1]>95]
    app=pool(APP);app=app[(x[app,1]>120)&(x[app,1]<190)]
    sets=[]
    def put(state,img,idx,label,mode):
        sets.append((state,img,d['q'][idx,:6],d['future'][idx,:6],label,mode))
    def pick(kind,n,early=False):
        a=bank[kind]
        ids=np.flatnonzero(numpy(a['delta']<0)if early else numpy(a['focus']))
        ix=rng.choice(ids,n)
        return numpy(a['hist'])[ix],a['vis'][ix].float()
    def shift(obs,offset,trend):
        q=obs[:,-1,:6].astype(float)
        dq=inverse(q,offset)
        dq+=inverse(q+dq,offset-geom(q,q+dq))
        obs[:,:,:6]+=dq[:,None]
        obs[:,:,:6]+=inverse(q+dq,trend)[:,None]*np.linspace(-1.,0.,8)[None,:,None]
        return obs
    def blend(v,a,w):
        return v.lerp(a,torch.tensor(w,dtype=torch.float32)[:,None,None,None])
    # Vary orientation, closure lag, camera and pose independently of longitudinal progress.
    for sign in (-1,1):
        for mode in (0,1,2):
            idx=pull
            n=len(idx);obs=h[idx].copy()
            e=np.c_[rng.uniform(1,42,n)*sign,rng.uniform(-8,6,n),rng.uniform(-22,12,n),
                np.deg2rad(rng.uniform(-7,7,(n,2))),np.deg2rad(rng.uniform(-43,-3,n))]
            trend=np.c_[sign*rng.uniform(0,12,n),rng.uniform(-24,-2,n),rng.uniform(-12,5,n),
                    np.deg2rad(rng.uniform(-5,5,(n,2))),np.deg2rad(rng.uniform(-10,2,n))]
            shift(obs,e,trend)
            hold=rng.uniform(8.,15.,n)
            obs[:,:,6]=hold[:,None]+rng.normal(0,.22,(n,8))
            a=vis[idx]
            cf='offset'if mode!=1 else 'travel'
            _,v=pick(cf,n,mode==2)
            m=blend(a,v,rng.uniform(.34,.96,n)if mode!=2 else rng.uniform(.21,.60,n))
            put(obs,m,idx,1,mode)
            # Pair with a visual sequence from a low-load event. Match the
            # joint histories across the two labels. No force at inference.
            low=obs.copy()
            low[:,:,6]=rng.uniform(3.,5.8,n)[:,None]+rng.normal(0,.16,(n,8))
            _,miss=pick('miss',n)
            if mode==0:
                lo=blend(a,miss,rng.uniform(.60,.95,n))
            elif mode==1:
                lo=a.clone()
                lo[:,:,1].lerp_(miss[:,:,1],.81)
            else:
                lo=blend(m,miss,rng.uniform(.19,.42,n))
            put(low,lo,idx,0,mode)
        # Increased wrist deviation at release, including when the hand is empty.
        for mode in [0,1]:
            ids=pool(OPEN)
            idx=rng.choice(ids,2*len(ids))
            n=len(idx)
            obs=h[idx].copy()
            e=np.c_[sign*rng.uniform(1,39,n),rng.uniform(-38.,18.,n),rng.uniform(-54,14,n),
                np.deg2rad(rng.uniform(-8,10,(n,2))),np.deg2rad(rng.uniform(-49,-6,n))]
            trend=np.c_[sign*rng.uniform(0,8,n),rng.uniform(-21,1,n),rng.uniform(-10,3,n),
                 np.deg2rad(rng.uniform(-5,5,(n,3)))]
            shift(obs,e,trend)
            start=rng.uniform(3.,15.,n)[:,None]
            finish=rng.uniform(9,50,n)[:,None]
            obs[:,:,6]=start+np.maximum(finish-start,0)*np.linspace(0,1,8)
            _,a=pick('miss',n)
            v=blend(vis[idx],a,rng.uniform(.22,.90,n))
            if mode==1:
                sample=rng.choice(pool(EXIT),n)
                v=blend(v,vis[sample],rng.uniform(.08,.5,n))
            put(obs,v,idx,3,mode)
        # Signed approach with local slopes and reference offsets.
        idx=np.repeat(app,2)
        n=len(idx);obs=h[idx].copy()
        goal=reftraj(x[idx,1])
        e=np.c_[goal[:,0]-x[idx,0]+sign*rng.uniform(4,16,n),rng.uniform(-1.,1.,n),
                rng.uniform(-2.,4.,n),np.deg2rad(rng.uniform(-3,3,(n,2))),np.deg2rad(rng.uniform(-10,10,n))]
        trend=np.c_[rng.uniform(-4,7,n),rng.uniform(-3,4,n),rng.uniform(-4,5,n),
                np.deg2rad(rng.uniform(-1.5,1.5,(n,3)))]
        shift(obs,e,trend)
        obs[:,:,6]=55.
        put(obs,vis[idx],idx,2,0)
    return sets

@torch.inference_mode()
def run(net,layers,sp):
    enc,scale,bias=layers
    lang=inc.cached(3,sp)['feature'][:1,0].cuda()
    groups=contexts(sp)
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
    path=sp+'_stress';pt(path+'.pt',g)
    meta=dict(sha=sha(D/(path+'.pt')),groups=torch.bincount(g['code']).tolist())
    save(path+'.json',meta)
    print(sp,meta,flush=True)
if __name__=='__main__':
    init()
    net=decoder();layers=state_layers()
    for sp in ('train','val'):run(net,layers,sp)
    assert unchanged()
