"""Balanced approach histories and independent low-load probes."""
from features import *
def normal_curve():
    grid=np.arange(85.,235.,1.)
    out=[]
    for key,v in database().items():
        if key not in ON:continue
        q=numpy(v['q'])[:v['c'],:6]
        x=fk(q)[0]
        w=np.exp(-.5*((grid[:,None]-x[None,:,1])/4.)**2)
        out.append(w@x/np.maximum(w.sum(1,keepdims=True),1e-30))
    return grid,np.median(np.stack(out),0)
def reftraj(y):
    meta=read(D/'reference_approach.json')
    return np.stack([np.interp(y,meta['grid'],v) for v in np.array(meta['median']).T],1)
@torch.inference_mode()
def more(sp,net,layers):
    rng=np.random.default_rng(3035 if sp=='train'else 5041)
    if sp=='train':
        grid,med=normal_curve()
        save('reference_approach.json',dict(grid=grid,median=med,train_only=True))
    lang=inc.cached(3,sp)['feature'][:1,0].cuda()
    enc,scale,shift=layers
    with torch.autocast('cuda',dtype=torch.bfloat16):
        gain=(1+scale(lang)).reshape(1,1,-1);bias=shift(lang).reshape(1,1,-1)
    def encode(hist,v):
        o=[]
        for i in range(0,len(hist),128):
            q=torch.as_tensor(hist[i:i+128],dtype=torch.float32,device='cuda')
            q[:,:,6]*=.001
            vis=v[i:i+len(q)].reshape(-1,8,2,512).float().cuda()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                token=(enc(q)*gain+bias).float()
                seq=torch.cat([lang[None,None].expand(len(q),8,1,512),vis,token.unsqueeze(-2)],2)
                o.append(net.temporal_transformer(seq.flatten(1,2))[:,-4].float().cpu())
        return torch.cat(o)
    arr=source(sp)
    docs=[b for b in arr if b['source']==1]
    d=concatenate(docs)
    hist=np.concatenate([b['hist']for b in docs])
    vis=torch.cat([b['vis'].reshape(-1,8,2,512)for b in docs])
    x=fk(d['q'][:,:6])[0]
    assert sha(D/'loss_examples.pt')==read(D/'loss_examples.json')['sha']
    lost=load(D/'loss_examples.pt')
    if sp=='train':lost=lost[:1]
    else:lost=lost[1:]
    missed_h=np.concatenate([numpy(a['hist'])for a in lost])
    missed_v=torch.cat([a['vis'].reshape(-1,8,2,512) for a in lost])
    missed_z=torch.cat([a['z']for a in lost])
    pieces=[]
    def put(z,h,ref,tag,kind,future,source):
        q=h[:,-1,:6]
        a=dict(z=z,q=torch.tensor(q),original=torch.as_tensor(ref),stage=torch.full((len(q),),tag),
             k=torch.full((len(q),),kind),source=torch.full((len(q),),source),future=torch.tensor(future))
        pieces.append(a)
    put(missed_z,missed_h,missed_h[:,-1,:6],FREE,0,missed_h[:,-1,:6],4)
    for z in [APP,CLOSE,PULL,OPEN]:
        ix=np.flatnonzero((d['stage']==z)&(x[:,1]>117 if z==APP else True)&d['ok'])
        nh=hist[ix];ob=d['q'][ix,:6]
        if z==APP:
            # Extra real-robot perturbations around a healthy approach envelope.
            # Draw independent wrist rotations so lateral pose cannot be guessed
            # from an otherwise correlated wrist trajectory alone.
            ranges=[(4,10),(8,17),(15,30)]
        else:ranges=[(1,17),(16,35)]
        for block,(lo,hi)in enumerate(ranges):
            n=len(ix)
            for sign in (1,-1):
                h=nh.copy()
                f=rng.uniform(lo,hi,n)*sign
                rz=rng.uniform(-17,14,n) if z==APP else rng.uniform(-45,15,n)
                dy=rng.uniform(-5,5,n)
                dz=rng.uniform(-5,12,n) if z==APP else rng.uniform(-48,10,n)
                if z==OPEN:dy-=rng.uniform(0,54,n)
                if z==CLOSE:dz=rng.uniform(-8,12,n)
                trans=np.c_[f,dy,dz,np.deg2rad(rng.uniform(-3,3,(n,2))),np.deg2rad(rz)]
                dq=inverse(ob,trans)
                dq+=inverse(ob+dq,trans-geom(ob,ob+dq))
                h[:,:,:6]+=dq[:,None].astype('f')
                v=vis[ix].clone()
                if z==PULL:
                    h[:,:,6]=rng.uniform(8.3,15,n)[:,None]
                    # Model a progressive lag along depth and height.
                    trend=np.c_[rng.uniform(-13,13,n),rng.uniform(-8,8,n),
                                rng.uniform(-12,5,n),np.zeros((n,3))]
                    h[:,:,:6]+=inverse(ob+dq,trend)[:,None]*np.linspace(-1,0,8)[None,:,None]
                if z==CLOSE and block==1:h[:,:,6]=rng.uniform(40,55,n)[:,None]
                if z==OPEN:h[:,:,6]=rng.uniform(8,25,n)[:,None]
                if z==APP:
                    h[:,:,6]=55.
                    if block==1:
                        drift=inverse(ob+dq,np.c_[rng.uniform(-6.,6.,n),np.zeros((n,5))])
                        h[:,:,:6]+=drift[:,None]*np.linspace(-1,0,8)[None,:,None]
                put(encode(h,v),h,ob,z,1+block,d['future'][ix],3)
        if z==PULL:
            # Use actual empty-closure visual features from a distinct source
            # paired with perturbed histories. This is synthetic, not a demo.
            for mix in (.55,1.):
                samp=rng.integers(0,len(missed_h),len(ix))
                hh=nh.copy();vv=vis[ix].float()
                hh[:,:,6]=missed_h[samp,:,6]
                vv[:,:,1].lerp_(missed_v[samp,:,1].float(),mix)
                put(encode(hh,vv),hh,ob,FREE,5,ob,4)
    data={k:torch.cat([v[k]for v in pieces])for k in pieces[0]}
    assert torch.isfinite(data['z']).all()
    path=sp+'_refined.pt';pt(path,data)
    info=dict(n=len(data['q']),count=torch.bincount(data['stage'],minlength=7).tolist(),
        sha=sha(D/path),missed=len(missed_h),peak_mib=torch.cuda.max_memory_reserved()//1048576)
    save(sp+'_refined.json',info);print(sp,info,flush=True)
if __name__=='__main__':
    init()
    net=decoder();layers=state_layers()
    for sp in ['train','val']:more(sp,net,layers)
    assert unchanged()
