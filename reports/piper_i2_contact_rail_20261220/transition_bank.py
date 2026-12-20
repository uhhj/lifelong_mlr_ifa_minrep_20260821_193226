"""Counterfactual low-aperture histories around release. Never relabel a real episode."""
from wide_bank import *
POST=9
def examples_around(sp):
    b=load_bank(sp);n=len(b['q'])
    g=numpy(b['group'])
    st=numpy(b['stage'][:n])
    eligible=numpy(b['ok']&b['valid'])&(numpy(b['typ'][:n])<=FIELD)
    near=np.zeros(n,bool)
    # Use offline episode boundaries only to choose training rows.
    for j in np.flatnonzero((st==OPEN)&eligible):
        ids=np.arange(max(j-7,0),min(j+7,n))
        near[ids[g[ids]==g[j]]]=True
    ids=np.flatnonzero(near&eligible&np.isin(st,[PULL,OPEN,EXIT]))
    et=np.flatnonzero(eligible&(st==CLOSE))
    rng=np.random.default_rng(29497 if sp=='train'else 29498)
    ids=np.r_[ids,rng.choice(et,len(ids)//3,replace=False)]
    rows=[];states=[];ages=[];variants=[]
    for k in [0,1,2,3,4,5,6]:
        h=numpy(b['h'])[ids].copy()
        if k:
            h,_=shifted(h,np.full(len(ids),PULL),k,rng)
        age=rng.integers(1,14,len(ids)).clip(max=8)
        free=rng.uniform(3.8,6.1,(len(ids),1))+rng.normal(0,.10,(len(ids),8))
        if k==0:age.fill(8);free.fill(5.)
        h[:,:,6]=np.where(np.arange(8)[None]>=8-age[:,None],free,h[:,:,6])
        valid=((h[:,:,:6]>=np.deg2rad(LIMITS)[:,0])&(h[:,:,:6]<=np.deg2rad(LIMITS)[:,1])).all((1,2))
        rows.append(ids[valid]);states.append(h[valid]);ages.append(age[valid]);variants.append(np.full(valid.sum(),20+k))
    row=np.concatenate(rows);n=len(row)
    return {k:torch.tensor(z)for k,z in dict(h=np.concatenate(states).astype('f'),typ=np.full(n,POST),
       stage=np.full(n,FREE),row=row,age=np.concatenate(ages),variant=np.concatenate(variants),pair=np.full(n,-1)).items()}
@torch.inference_mode()
def run():
    prep()
    net=model();enc=Recent(net)
    data={}
    for sp in ['val','train']:
        meta=examples_around(sp)
        savept(sp+'_post',meta)
        images=load_bank(sp,True).cuda()
        q=meta['h'].cuda();idx=meta['row'].cuda()
        norms={}
        for mode in ['original','recent']:
            z=[]
            for j in range(0,len(idx),128):
                take=slice(j,j+128)
                a=q[take].clone()
                if mode!='original':a[:,:,6]=signal(a[:,:,6],RECENT[mode],enc.scale)*1000.
                tok=Encode.tokens(enc,a,images[idx[take]],MODES['original'])
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    z.append(net.temporal_transformer(tok)[:,-4].float().cpu())
            z=torch.cat(z)
            assert z.shape==(len(q),512) and torch.isfinite(z).all()
            fn=sp+'_post_'+mode
            savept(fn,z)
            norms[mode]=sha(OUT/(fn+'.pt'))
        data[sp]=dict(n=len(q),source_windows=len(idx.unique()),features=norms,sha=sha(OUT/(sp+'_post.pt')))
        print(sp,data[sp],flush=True)
    assert clean()
    save('post',dict(data=data,source=sha(Path(__file__)),station_ok=True))
    print('PASS',flush=True)
def post(sp,mode=None):
    p=OUT/(sp+'_post'+('_'+mode if mode else '')+'.pt')
    v=val('post')['data'][sp]
    assert sha(p)==(v['sha']if not mode else v['features'][mode])
    return load(p)
def post_bank(sp):
    b=full_bank(sp)
    for k,v in post(sp).items():b[k]=torch.cat([b[k],v])
    return b
def post_z(sp,mode):
    return torch.cat([full_z(sp,mode),post(sp,mode)])
if __name__=='__main__':run()
