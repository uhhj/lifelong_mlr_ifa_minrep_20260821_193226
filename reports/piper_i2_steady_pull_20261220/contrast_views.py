"""Separate actual cube grasp from an inconsistent late wrist and drawer pose."""
from stress import *
from support import ROSTER,source as origin
def contexts2(sp):
    old=[r for r in source(sp)if r['source']==1]
    rng=np.random.default_rng(29030 if sp=='train'else 23031)
    d=concatenate(old)
    offset=0;grab=[]
    md=read(PRE/'support.json')['items']
    for a in old:
        group=a['group']-100
        key=ROSTER[group]
        file=origin(key)
        assert md[group]['source']==sha(file)
        _,_,op,clear=a['marks'][:4]
        n=len(a['hist'])
        if clear+90<n:
            u=np.array([json.loads(line)['sent'][6]for line in file.open('rb')if b'"sent":'in line][:n])
            i=next((k for k in range(clear+50,n) if u[k]<=30),None)
            if i is not None:
                pick=np.arange(i+4,min(n,i+54))
                grab.extend(offset+pick[a['ok'][pick]&(u[pick]<=30)&(a['tag'][pick]==LATE)])
        offset+=n
    grab=np.array(grab)
    assert len(grab)>75
    h=np.concatenate([a['hist']for a in old]).astype('f')
    vis=torch.cat([a['vis'].reshape(-1,8,2,512)for a in old]).float()
    storage=[]
    x=fk(d['q'][:,:6])[0]
    def put(obs,v,idx,code,kind):
        storage.append((obs,v,d['q'][idx,:6],d['future'][idx,:6],code,kind))
    move=np.flatnonzero((d['stage']==PULL)&(x[:,1]>102)&d['ok']&d['valid'])
    fresh=np.flatnonzero((d['stage']==PULL)&(d['rel'][:,1]>1)&(d['rel'][:,1]<14)&d['ok'])
    late=np.flatnonzero((d['stage']==OPEN)&d['ok']&d['valid'])
    for m in range(4):
        n=len(move)
        ix=rng.choice(move,n)
        ref=rng.choice(late,n)
        delayed=rng.choice(fresh,n)
        cube=rng.choice(grab,n)
        base=h[ix].copy()
        q=base[:,-1,:6].astype(float)
        tx=np.c_[rng.uniform(-25,24,n),rng.uniform(62,147,n)-x[ix,1],rng.uniform(-25,28,n)-x[ix,2],
                 np.deg2rad(rng.uniform(-7,7,(n,2))),np.deg2rad(rng.uniform(-53,-9,n))]
        dq=inverse(q,tx);dq+=inverse(q+dq,tx-geom(q,q+dq))
        drift=inverse(q+dq,np.c_[rng.uniform(-7,6,n),rng.uniform(-19,2,n),rng.uniform(-9,5,n),np.deg2rad(rng.uniform(-5,5,(n,3)))])
        base[:,:,:6]+=dq[:,None]+drift[:,None]*np.linspace(-1,0,8)[None,:,None]
        # Natural later observations are preservation anchors. For a conflicted
        # wrist view use neutral displacement and no labels from later controls.
        uncoupled=base.copy()
        initial=rng.uniform(3.,8.,n)[:,None]
        extra=rng.uniform(0,36,n)[:,None] if m in (1,2)else rng.uniform(0,.8,n)[:,None]
        uncoupled[:,:,6]=initial+extra*np.linspace(0.,1.,8)
        v=vis[delayed].clone()
        z=vis[cube]
        strength=torch.tensor(rng.uniform(.48,.97,(n,1,1)),dtype=torch.float32)
        if m==0:
            v[:,:,1]=v[:,:,1].lerp(z[:,:,1],strength)
        if m==1:
            v[:,:,1]=z[:,:,1]
            v[:,:,0].lerp_(vis[ref,:,0],.18)
        if m==2:
            v=vis[ref].lerp(z,strength[:,None])
        if m==3:
            v[:,:,0]=v[:,:,0].lerp(z[:,:,0],strength)
            v[:,:,1].lerp_(vis[ref,:,1],.64)
        put(uncoupled,v,ref if m in (1,2)else ix,3 if m in (1,2)else 0,m)
        # Keep arm motion when the views agree with a held handle.
        base[:,:,6]=rng.uniform(8.,15.,n)[:,None]
        occupied=vis[ix].clone()
        occupied[:,:,1].lerp_(vis[delayed,:,1],.21)
        put(base,occupied,ix,1,m)
    put(h[grab],vis[grab],grab,2,0)
    return storage
@torch.inference_mode()
def run(net,layers,sp):
    enc,scale,bias=layers
    lang=inc.cached(3,sp)['feature'][:1,0].cuda()
    groups=contexts2(sp)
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
    path=sp+'_contrast';pt(path+'.pt',g)
    meta=dict(sha=sha(D/(path+'.pt')),groups=torch.bincount(g['code']).tolist())
    save(path+'.json',meta)
    print(sp,meta,flush=True)
if __name__=='__main__':
    init()
    net=decoder();layers=state_layers()
    for sp in ('train','val'):run(net,layers,sp)
    assert unchanged()
