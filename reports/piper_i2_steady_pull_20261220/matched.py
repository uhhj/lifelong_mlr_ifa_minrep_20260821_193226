"""Counterbalance atypical arm histories, empty jaws and visible grip. Training probes only."""
from refine_features import *
def gen(sp):
    rng=np.random.default_rng(14402040 if sp=='train' else 4042026)
    items=source(sp)
    docs=[b for b in items if b['source']==1]
    d=concatenate(docs)
    hist=np.concatenate([a['hist']for a in docs])
    vis=torch.cat([a['vis'].reshape(-1,8,2,512)for a in docs]).float()
    x=fk(d['q'][:,:6])[0]
    loss=load(D/'loss_examples.pt')
    loss=loss[:1] if sp=='train' else loss[1:]
    ev=torch.cat([a['vis'].reshape(-1,8,2,512)for a in loss]).float()
    eh=np.concatenate([numpy(a['hist'])for a in loss])
    outs=[]
    idx=np.flatnonzero((d['stage']==PULL)&(x[:,1]>92.)&d['ok'])
    for sign in [-1,1]:
        for mode in (0,1,2):
            # Full histories with lateral motion, roll and height offsets. Balance
            # the two directions and keep the held-aperture context independent.
            n=len(idx);obs=hist[idx].copy();v=vis[idx].clone()
            base=obs[:,-1,:6].astype(float)
            trans=np.c_[rng.uniform(2,39,n)*sign,rng.uniform(-9,8,n),
                     rng.uniform(-13,16,n) if mode!=2 else rng.uniform(-39,2,n),
                     np.deg2rad(rng.uniform(-6,6,(n,2))),np.deg2rad(rng.uniform(-34,18,n))]
            dq=inverse(base,trans)
            dq+=inverse(base+dq,trans-geom(base,base+dq))
            obs[:,:,:6]+=dq[:,None].astype('f')
            trend=inverse(base+dq,np.c_[rng.uniform(0,15,n)*sign,rng.uniform(-11,4,n),
                     rng.uniform(-10,5,n),np.deg2rad(rng.uniform(-5,5,(n,3)))])
            obs[:,:,:6]+=trend[:,None]*np.linspace(-1,0,8)[None,:,None]
            side=rng.integers(0,len(ev),n)
            alternate=rng.choice(idx,n)
            if mode==1:
                v[:,:,1].lerp_(vis[alternate,:,1],.54)
            if mode==2:
                v[:,:,1].lerp_(ev[side,:,1],.17)
            # Aperture trajectories remain distinct. No contact force or other
            # signal is available to the deployed policy.
            sampled=rng.uniform(8.0,15.,n)[:,None]+rng.normal(0,.32,(n,8))
            obs[:,:,6]=sampled
            ref=d['q'][idx,:6];future=d['future'][idx,:6]
            outs.append((obs,v,ref,future,1,mode))
            low=obs.copy()
            low[:,:,6]=rng.uniform(4.7,5.3,n)[:,None]+rng.normal(0,.16,(n,8))
            if mode==1:low[:,:,6]=eh[side,:,6]
            if mode==0:
                alternate=v
            else:
                alternate=v.clone()
                alternate[:,:,1].lerp_(ev[side,:,1],.83 if mode==1 else 1.)
            outs.append((low,alternate,ref,future,0,mode))
    # Additional small lateral perturbations from normal starts with different
    # within-window trends, from held-out groups for validation.
    index=np.flatnonzero((d['stage']==APP)&(x[:,1]>=123)&(x[:,1]<=193)&d['ok'])
    for sign in [-1,1]:
        for trend in (-1,0,1):
            obs=hist[index].copy();n=len(obs)
            v=vis[index].clone()
            base=obs[:,-1,:6].astype(float)
            target=reftraj(x[index,1])
            tx=target[:,0]+sign*rng.uniform(5,18,n)
            trans=np.c_[tx-x[index,0],rng.uniform(-2,2,n),rng.uniform(-4,9,n),
                  np.deg2rad(rng.uniform(-4,4,(n,2))),np.deg2rad(rng.uniform(-11,12,n))]
            dq=inverse(base,trans)
            dq+=inverse(base+dq,trans-geom(base,base+dq))
            obs[:,:,:6]+=dq[:,None].astype('f')
            slope=inverse(base+dq,np.c_[rng.uniform(1,10,n)*trend,rng.uniform(-4,4,n),
                         rng.uniform(-5,5,n),np.deg2rad(rng.uniform(-2,2,(n,3)))])
            obs[:,:,:6]+=slope[:,None]*np.linspace(-1,0,8)[None,:,None]
            obs[:,:,6]=rng.uniform(50,56,n)[:,None]
            if trend!=0:
                k=np.maximum(0,index-rng.integers(1,7,n))
                assert np.array_equal(d['group'][k],d['group'][index])
                v[:,:,1].lerp_(vis[k,:,1],.23)
            outs.append((obs,v,d['q'][index,:6],d['future'][index,:6],2,trend+1))
    return outs

@torch.inference_mode()
def create(net,layers,sp):
    lang=inc.cached(3,sp)['feature'][:1,0].cuda()
    enc,scale,shift=layers
    with torch.autocast('cuda',dtype=torch.bfloat16):
        gain=(1+scale(lang)).reshape(1,1,-1)
        bias=shift(lang).reshape(1,1,-1)
    groups=gen(sp)
    sets=[];diff=[]
    for hist,vis,ref,f,code,mode in groups:
        chunks=[]
        for j in range(0,len(hist),128):
            obs=torch.tensor(hist[j:j+128],device='cuda',dtype=torch.float32)
            obs[:,:,6]*=.001
            with torch.autocast('cuda',dtype=torch.bfloat16):
                state=(enc(obs)*gain+bias).float()
                z=torch.cat([lang[None,None].expand(len(obs),8,1,512),vis[j:j+len(obs)].cuda(),state.unsqueeze(-2)],2)
                chunks.append(net.temporal_transformer(z.flatten(1,2))[:,-4].float().cpu())
        z=torch.cat(chunks)
        assert torch.isfinite(z).all()
        if code==0:
            v=sets[-1]['z']
            diff.append(dict(mode=mode,pair=len(z),cos=rnd(F.cosine_similarity(v,z).mean()),identical=int((v==z).all(1).sum())))
        sets.append(dict(z=z,q=torch.tensor(hist[:,-1,:6]),ref=torch.tensor(ref),future=torch.tensor(f),
                code=torch.full((len(hist),),code),mode=torch.full((len(hist),),mode)))
    data={k:torch.cat([v[k] for v in sets])for k in sets[0]}
    pt(sp+'_pairs.pt',data)
    info=dict(groups=torch.bincount(data['code']).tolist(),same_image_pairs=diff,sha=sha(D/(sp+'_pairs.pt')))
    save(sp+'_pairs.json',info)
    print(sp,info,flush=True)
if __name__=='__main__':
    init()
    net=decoder();layers=state_layers()
    for sp in ('train','val'):create(net,layers,sp)
    assert unchanged()
