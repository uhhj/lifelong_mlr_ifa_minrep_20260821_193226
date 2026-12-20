"""Offline augmentation. Use measured rates and earlier views within the source episode.
Synthetic misses supervise translation only, never change A23. No replay trace is used.
"""
from augmented import *
from contact_bank import EMPTY_REAL
def cases():
    sp='train'
    b=load_bank(sp)
    group=numpy(b['group'])
    n=len(group)
    stage=numpy(b['stage'][:n]);kind=numpy(b['typ'][:n])
    valid=numpy(b['valid']&b['ok'])
    hist=numpy(b['h'][:n]).astype(float)
    ok=valid&np.isin(stage,[CLOSE,PULL,OPEN,EXIT])&np.isin(kind,[REAL,FIELD])
    # The first real low-width trajectory is a training example, not a label from the field audit.
    seeds=hist[(kind==EMPTY_REAL)&valid,:,6]
    assert len(seeds)==41
    low=np.median(seeds[:,-1])
    early=seeds[seeds[:,0]-seeds[:,-1]>4]
    assert len(early)
    lim=np.deg2rad(LIMITS)
    rng=np.random.default_rng(87512)
    blocks=[]
    for k in range(6):
        j=np.flatnonzero(ok)
        base=hist[j].copy()
        m=len(j)
        first=base[:,-1,:6]
        # Apply a rigid perturbation, preserving the joint history and wrist continuity.
        move=rng.uniform([-53.,-22.,-32.],[42.,26.,15.],(m,3))
        off=np.c_[move,np.deg2rad(rng.uniform(-5.,5.,(m,2))),np.zeros(m)]
        d=inverse(first,off)
        d+=inverse(first+d,off-geom(first,first+d))
        d[:,5]=np.deg2rad(rng.uniform(-100.,21.,m))-first[:,5]
        if k==0:d*=.24
        base[:,:,:6]+=d[:,None]
        v=base[:,:,:6]
        mask=((v>=lim[:,0])&(v<=lim[:,1])).all((1,2))&(np.max(abs(d[:,:5]),1)<.55)
        p=fk(v[:,-1])[0]
        mask&=(p[:,2]<64.)&(p[:,1]>42.)
        # Vary the decay speed and the length of the low-width suffix.
        width=early[rng.integers(len(early),size=m)]
        if k%3==0:
            scale=rng.uniform(.69,1.28,(m,1))
            w=(width-low)*scale+low
        elif k%3==1:
            t=np.arange(8)[None,:]/7.
            end=rng.uniform(.04,1.01,(m,1))
            w=low+rng.uniform(6.,15.,(m,1))*(1.-t)**rng.uniform(1.5,3.25,(m,1))+end*t
        else:
            w=low+rng.normal(0.,.14,(m,1))
            w=np.repeat(w,8,1)
        w+=rng.normal(0.,.066,(m,8))
        base[:,:,6]=w
        j=j[mask];base=base[mask]
        # Present the recorded image or a slightly earlier view in the same episode.
        ix=j-rng.integers(0,9,len(j))
        ix=np.where((ix>=0)&(group[ix]==group[j])&valid[ix],ix,j)
        assert np.all(group[ix]==group[j]) and np.all(ix<=j)
        blocks.append((j,ix,base.astype('f'),np.full(len(j),50+k)))
    j,ix,h,variant=[np.concatenate(v)for v in zip(*blocks)]
    n=len(j)
    info=dict(count=n,episode_count=int(len(np.unique(group[j]))),source_count=int(len(np.unique(j))),views=sig(ix),
           source=sig(j),width_percentiles=rnd(np.percentile(h[:,-1,6],[5,50,95])),prototypes=len(early))
    return {k:torch.as_tensor(v)for k,v in dict(h=h,row=j,stage=np.full(n,FREE),variant=variant,typ=np.full(n,POST),
            age=np.ones(n,dtype=int),pair=np.full(n,-1)).items()},ix,info
@torch.inference_mode()
def build():
    begin()
    net=source_model();enc=Recent(net)
    b,view,info=cases()
    images=load_bank('train',True).cuda()
    q=b['h'].cuda();ix=torch.as_tensor(view,device='cuda')
    z=[]
    for j in range(0,len(q),128):
        sl=slice(j,j+128)
        v=q[sl].clone()
        v[:,:,6]=signal(v[:,:,6],RECENT['recent'],enc.scale)*1000.
        tok=Encode.tokens(enc,v,images[ix[sl]],MODES['original'])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z.append(net.temporal_transformer(tok)[:,-4].float().cpu())
    z=torch.cat(z)
    assert z.shape==(len(q),512) and torch.isfinite(z).all()
    store_pt('easing_private',dict(b=b,z=z))
    assert verify()
    write('easing',dict(train=info,cache=sha(DEST/'easing_private.pt'),at=clock(),code=sha(Path(__file__))))
    print('PASS',info)
if __name__=='__main__':build()
