"""Generate transition and release negatives from train and validation only, separately."""
from origin import *
from transition_bank import POST,post_bank,post_z
from wide_bank import Recent,Encode,MODES,RECENT,load_bank,LIMITS,signal
from contact_bank import REAL,FIELD
def collection(sp):
    b=load_bank(sp)
    g=numpy(b['group']);n=len(g)
    st=numpy(b['stage'][:n]);kind=numpy(b['typ'][:n])
    ok=numpy(b['ok']&b['valid'])&np.isin(kind,[REAL,FIELD])
    j=np.arange(n)
    dist=np.full(n,9999)
    for i in np.flatnonzero((st==OPEN)&(np.roll(st,1)!=OPEN)):
        mask=(g==g[i])&(j>=i-15)&(j<=i+31)
        dist[mask]=j[mask]-i
    valid=ok&np.isin(st,[PULL,OPEN,EXIT,CLOSE])
    hist=numpy(b['h'][:n])
    early=np.flatnonzero(valid&np.isin(st,[PULL,CLOSE]))
    late=np.flatnonzero(valid&(dist<9999))
    rng=np.random.default_rng(4251 if sp=='train' else 4252)
    lim=np.deg2rad(LIMITS)
    sets=[]
    for k in range(10):
        ix=np.r_[late,rng.choice(early,len(late),replace=False)]
        N=len(ix)
        q=hist[ix].copy().astype(float)
        a=q[:,-1,:6]
        shift=rng.uniform([-55,-20,-35],[58,20,21],size=(N,3))
        tilt=np.deg2rad(rng.uniform(-7.,7.,size=(N,3)))
        tilt[:,2]=0
        v=np.c_[shift,tilt]
        d=inverse(a,v)
        d+=inverse(a+d,v-geom(a,a+d))
        spin=rng.uniform(-98,28,N)
        if k%3==0:spin=rng.uniform(-103,-64,N)
        if k%3==2:spin=rng.uniform(-25,22,N)
        d[:,5]=np.deg2rad(spin)-a[:,5]
        rate=inverse(a+d,np.c_[rng.uniform(-9,9,(N,3)),np.zeros((N,3))])
        q[:,:,:6]+=d[:,None]+np.linspace(-1.,0.,8)[None,:,None]*rate[:,None]
        inside=((q[:,:,:6]>=lim[:,0])&(q[:,:,:6]<=lim[:,1])).all((1,2))&(abs(d[:,:5]).max(1)<.56)
        pos=fk(q[:,-1,:6])[0]
        inside&=(pos[:,2]<51.)&(pos[:,1]>38.)
        ix=ix[inside];q=q[inside];N=len(ix)
        age=rng.integers(1,24,N).clip(1,8)
        widths=(rng.normal(5.,.22,(N,1)) if k%2==0 else rng.uniform(3.85,6.03,(N,1)))+rng.normal(0,.105,(N,8))
        if k%2==0:q[:,:,6]=rng.uniform(8.,15.,(N,1))
        q[:,:,6]=np.where(np.arange(8)[None,:]>=8-age[:,None],widths,q[:,:,6])
        view=ix-rng.integers(0,5,N)
        view=np.where((view>=0)&(g[view]==g[ix])&ok[view],view,ix)
        assert np.all(g[view]==g[ix]) and (view<=ix).all()
        sets.append((ix,view,q.astype(np.float32),age,np.full(N,k+30)))
    ix,view,q,age,tag=[np.concatenate(t)for t in zip(*sets)]
    assert np.all(valid[ix]) and np.isfinite(q).all()
    n=len(ix)
    info=dict(source=int(len(np.unique(ix))),n=n,late=int((dist[ix]<9999).sum()),
       stage=np.bincount(st[ix],minlength=7),unique_groups=len(np.unique(g[ix])),
       ages=np.bincount(age),timestamps_ok=True,view_sha=sig(view))
    return {k:torch.as_tensor(v) for k,v in dict(h=q,row=ix,stage=np.full(n,FREE),variant=tag,
        typ=np.full(n,POST),age=age,pair=np.full(n,-1)).items()},view,info
@torch.inference_mode()
def generate():
    begin()
    net=source_model();enc=Recent(net)
    records={}
    for sp in ['val','train']:
        b,view,info=collection(sp)
        assert len(b['row'])>500
        images=load_bank(sp,True).cuda()
        q=b['h'].cuda()
        ix=torch.as_tensor(view,device='cuda')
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
        store_pt(sp+'_disturbed',dict(b=b,z=z))
        records[sp]=dict(info,cache=sha(DEST/(sp+'_disturbed.pt')))
        print(sp,info,flush=True)
    assert verify()
    write('disturbed',dict(splits=records,code=sha(Path(__file__)),source=result('indices')['split'],at=clock()))
    print('PASS AUGMENTATION')
def extra(sp):
    p=DEST/(sp+'_disturbed.pt')
    assert sha(p)==result('disturbed')['splits'][sp]['cache']
    return load(p)
def bank(sp):
    b=post_bank(sp)
    for k,v in extra(sp)['b'].items():b[k]=torch.cat([b[k],v])
    return b
def tokens(sp,key):
    # The old raw teacher is recomputed in Context.teacher using recent tokens
    # for every sample. Extra rows all supervise empty targets.
    return torch.cat([post_z(sp,key),extra(sp)['z']])
if __name__=='__main__':generate()
