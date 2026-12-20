"""Stratified out-of-centre training. No pose filter in the policy.
Additional states and image tokens are drawn from the original split only.
"""
from recent_input import *
from bus import LIMITS
MORE=['original','recent','last']
def examples(sp):
    b=load_bank(sp)
    rng=np.random.default_rng(3825 if sp=='train'else 3826)
    idx=numpy(b['row'][(b['typ']==AUG_ON)&(b['variant']==1)])
    assert len(np.unique(idx))==len(idx)
    lim=np.deg2rad(LIMITS)
    q=numpy(b['h'])[idx]
    n=len(q)
    src=q[:,-1,:6].astype(float)
    p=fk(src)[0]
    blocks=[]
    for k in range(8):
        # Mirror transverse shifts. Independently vary height, inclination,
        # terminal rotation, local descent rate and time of contact loss.
        sign=1 if k%2==0 else -1
        dx=sign*rng.uniform(8,58,n)
        dy=rng.uniform(-12,15,n)
        dz=rng.uniform(-41,23,n)
        tilt=np.deg2rad(rng.uniform(-8,8,(n,2)))
        rot=np.deg2rad(rng.uniform(-99,-56 if k<6 else -27,n))
        v=np.c_[dx,dy,dz,tilt,np.zeros(n)]
        u=inverse(src,v)
        u+=inverse(src+u,v-geom(src,src+u))
        u[:,5]=rot-src[:,5]
        velocity=rng.uniform([-11,-10,-13],[11,9,10],(n,3))
        slope=inverse(src+u,np.c_[velocity,np.zeros_like(velocity)])
        h=q.copy().astype(float)
        h[:,:,:6]+=u[:,None]+slope[:,None]*np.linspace(-1.,0.,8)[None,:,None]
        ok=((h[:,:,:6]>=lim[:,0])&(h[:,:,:6]<=lim[:,1])).all((1,2))
        ok&=np.max(abs(u[:,:5]),axis=1)<.53
        count=int(ok.sum())
        assert count>10
        h=h[ok]
        h[:,:,6]=rng.uniform(7.5,16.,(count,1))+rng.normal(0,.16,(count,8))
        age=rng.integers(1,11,count).clip(max=8)
        low=rng.uniform(3.3,6.2,(count,1))+rng.normal(0,.15,(count,8))
        absent=h.copy()
        absent[:,:,6]=np.where(np.arange(8)[None]>=8-age[:,None],low,h[:,:,6])
        view=idx[ok]
        # In half the examples retain slightly older views from the same
        # recording. Emulate small delays, never use frames from the future.
        if k>=4:
            shifted=view-rng.integers(1,6,count)
            groups=numpy(b['group'])
            valid=(shifted>=0)&(groups[view]==groups[shifted])
            view=np.where(valid,shifted,view)
            assert (view<=idx[ok]).all() and (groups[view]==groups[idx[ok]]).all()
        blocks.append((idx[ok],view,h,absent,age,np.full(count,10+k)))
    row,view,on,off,age,var=[np.concatenate(v) for v in zip(*blocks)]
    m=len(on)
    pair=np.arange(m)+int(b['pair'].max())+1
    both=lambda a:np.concatenate([a,a])
    meta=dict(row=both(row),typ=np.repeat([AUG_ON,AUG_OFF],m),h=np.concatenate([on,off]).astype('f'),
              stage=np.repeat([PULL,FREE],m),variant=both(var),age=both(age),pair=both(pair))
    assert (meta['h'][:m,:,:6]==meta['h'][m:,:,:6]).all()
    meta.update(view=both(view))
    assert (numpy(b['stage'])[row]==PULL).all()
    return {k:torch.as_tensor(v)for k,v in meta.items()}

@torch.inference_mode()
def run():
    prep()
    net=model()
    enc=Recent(net)
    output={}
    for sp in ['val','train']:
        additions=examples(sp)
        n=len(additions['row'])//2
        q=additions['h'].cuda()
        g=fk(numpy(q[:n,-1,:6]))[0]
        images=load_bank(sp,True).cuda()
        view=additions['view'].cuda()
        savept(sp+'_wide',additions)
        meta=dict(n=n,shifted=int(sum(additions['view'][:n]!=additions['row'][:n])),states=sha(OUT/(sp+'_wide.pt')),
             x=stats(g[:,0]),z=stats(g[:,2]),j6=stats(np.degrees(numpy(q[:n,-1,5]))),features={})
        for mode in MORE:
            z=[]
            for first in range(0,len(q),128):
                sl=slice(first,first+128)
                a=q[sl].clone()
                if mode!='original':
                    a[:,:,6]=signal(a[:,:,6],RECENT[mode],enc.scale)*1000.
                tokens=Encode.tokens(enc,a,images[view[sl]],MODES['original'])
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    latent=net.temporal_transformer(tokens)[:,-4].float()
                z.append(latent.cpu())
            latent=torch.cat(z)
            assert latent.shape==(2*n,512) and torch.isfinite(latent).all()
            path=sp+'_wide_'+mode
            savept(path,latent)
            meta['features'][mode]=sha(OUT/(path+'.pt'))
            print(sp,n,mode,stats(numpy((latent[:n]-latent[n:]).norm(dim=1))),flush=True)
        output[sp]=meta
    assert clean()
    save('wide',dict(splits=output,params=RECENT,source=sha(Path(__file__)),station_ok=clean(),at=clock()))
    print('PASS WIDE',flush=True)
def checked(sp,mode=None):
    m=val('wide')['splits'][sp]
    path=OUT/(sp+'_wide'+('' if mode is None else '_'+mode)+'.pt')
    assert sha(path)==(m['states']if mode is None else m['features'][mode])
    return load(path)
def full_bank(sp):
    b=load_bank(sp)
    for key,arr in checked(sp).items():
        if key!='view':b[key]=torch.cat([b[key],arr])
    return b
def full_z(sp,mode):
    return torch.cat([cache_z(sp,mode),checked(sp,mode)])
if __name__=='__main__':run()
