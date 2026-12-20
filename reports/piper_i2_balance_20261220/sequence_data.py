"""Matched synthetic high/low 6-call pairs. Transfer old delays and motion to new measured poses.
Only train/val groups from the original split; no replay or test features enter this file."""
from origin import *
from contexts import *
from transition_bank import Recent,signal,RECENT,Encode,MODES
from contact_bank import load_bank
from bus import LIMITS
from response_data import record

def examples(sp):
    inp=load_bank(sp)
    train=samples('train')
    w,_=kernel(train)
    records=[];index=[];paired=[]
    traces=train if sp=='train' else samples('val')
    for name,trace in zip(ON if sp=='train'else HOLD,traces):
        a=np.flatnonzero(numpy(inp['group'])==100+ROSTER.index(name))
        ix=trace.windows(6)
        assert np.allclose(numpy(inp['h'])[a[:trace.segment[1]],-1,:6],trace.q[:trace.segment[1]],atol=1e-4)
        seq=a[ix[:,None]+np.arange(6)]
        assert np.all(numpy(inp['stage'])[seq]==PULL)
        origin,free,obs,dt=record(trace,ix,w)
        rows=ix[:,None]+np.arange(7)
        xm=np.stack([trace.q[rows],trace.m[rows]],2)
        cmd=trace.u[rows[:,:6]]-origin[:,None]
        raw=xm-origin[:,None,None]-(obs*cmd[:,None,None]).sum(3)
        records.append((origin,free,obs,dt,raw));index.append(seq)
    ids=np.vstack(index)
    start,free,obs,dt,raw=[np.concatenate(part)for part in zip(*records)]
    h=numpy(inp['h'])[ids]
    valid=numpy(inp['ok']&inp['valid'])[ids].all(1)
    q=h[:,0,-1,:6].astype(float)
    assert abs(start+free[:,0,0]-q).max()<1.e-5
    rng=np.random.default_rng(60378 if sp=='train'else 81191)
    lim=np.deg2rad(LIMITS)
    blocks=[]
    for k in range(7):
        n=len(q)
        p=h.copy().astype(float)
        xs=start.copy();z0=free.copy();zp=raw.copy()
        if k:
            shift=np.c_[rng.uniform(-54.,60.,n),rng.uniform(-15.,14.,n),rng.uniform(-38.,20.,n),
                    np.deg2rad(rng.uniform(-5,5,(n,2))),np.zeros(n)]
            d=inverse(q,shift)
            d+=inverse(q+d,shift-geom(q,q+d))
            d[:,5]=np.deg2rad(rng.uniform(-99,-48 if k<5 else 10,n))-q[:,5]
            J=jacobian(q+d)*np.array([1,1,1,85,85,85])[None,:,None]
            K=jacobian(q)*np.array([1,1,1,85,85,85])[None,:,None]
            jt=J.transpose(0,2,1)
            R=np.linalg.solve(jt@J+np.eye(6)*9.**2,jt@K)
            def adjust(x):return np.einsum('bij,b...j->b...i',R,x)
            z0=adjust(free)
            zp=adjust(raw)
            xs=q+d-z0[:,0,0]
            p[:,:,:,:6]=(q+d)[:,None,None]+adjust(p[:,:,:,:6]-q[:,None,None])
        ok=((p[:,:,:,:6]>=lim[:,0])&(p[:,:,:,:6]<=lim[:,1])).all((1,2,3))&valid
        ok&=((xs>=lim[:,0])&(xs<=lim[:,1])).all(1)
        count=int(ok.sum())
        assert count>10
        p=p[ok]
        if k:p[:,:,:,6]=rng.uniform(8.3,15.6,(count,1,1))+rng.normal(0,.13,(count,6,8))
        off=p.copy()
        age=rng.integers(1,14,count).clip(1,8)
        span=age[:,None]+np.arange(6)[None]
        lo=rng.normal(5.,.29,(count,1,1))+rng.normal(0.,.092,(count,6,8))
        off[:,:,:,6]=np.where(np.arange(8)[None,None,:]>=8-span[:,:,None],lo,p[:,:,:,6])
        assert np.array_equal(p[:,:,:,:6],off[:,:,:,:6])
        pair=np.stack([p,off],1).astype('f')
        blocks.append(dict(row=ids[ok],h=pair,zero=xs[ok],free=z0[ok],paired=zp[ok],
            weights=obs[ok],interval=dt[ok],kind=np.full(count,k)))
    data={k:np.concatenate([v[k]for v in blocks],0)for k in blocks[0]}
    assert np.all(data['h'][:,1,:,-1,6]<6.6)
    assert np.max(abs(data['zero']+data['free'][:,0,0]-data['h'][:,0,0,-1,:6]))<1e-5
    return {k:torch.as_tensor(v) for k,v in data.items()},valid
@torch.inference_mode()
def generate():
    begin()
    net=source_model()
    enc=Recent(net)
    stats={}
    for sp in ['val','train']:
        b,usable=examples(sp)
        images=load_bank(sp,True).cuda()
        q=b['h'].reshape(-1,8,7).cuda()
        n=len(b['row'])
        view=b['row'][:,None].expand(-1,2,-1).reshape(-1).cuda()
        z=[]
        for i in range(0,len(q),128):
            j=slice(i,i+128)
            v=q[j].clone()
            v[:,:,6]=signal(v[:,:,6],RECENT['recent'],enc.scale)*1000.
            tok=Encode.tokens(enc,v,images[view[j]],MODES['original'])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z.append(net.temporal_transformer(tok)[:,-4].float().cpu())
        z=torch.cat(z)
        assert z.shape==(len(q),512) and torch.isfinite(z).all()
        b['z']=z.reshape(n,2,6,512)
        name=sp+'_temporal'
        store_pt(name,b)
        m=dict(n=n,views=len(z),domains=np.bincount(b['kind']),valid=int(usable.sum()),raw=len(usable),
            ids=sig(b['row'].numpy()),sha=sha(DEST/(name+'.pt')))
        stats[sp]=m
        print(sp,m,flush=True)
    assert verify()
    write('temporal',dict(stats=stats,at=clock(),code=sha(Path(__file__)),station_ok=True))
    print('PASS SEQUENCES')
def dataset(sp):
    p=DEST/(sp+'_temporal.pt')
    assert result('temporal')['stats'][sp]['sha']==sha(p)
    return load(p)
if __name__=='__main__':generate()
