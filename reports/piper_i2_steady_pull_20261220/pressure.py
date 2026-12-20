"""Offline landmark supervision from the already split I2 historical contexts."""
from stress import *
from support import source as origin, ROSTER

def times(sp):
    support=read(PRE/'support.json')['items']
    items=[a for a in source(sp) if a['source']==1]
    out=[];report=[]
    rng=np.random.default_rng(90346 if sp=='train' else 90347)
    for it in items:
        key=ROSTER[it['group']-100]
        assert key in (ON if sp=='train' else HOLD)
        f=origin(key);sig=sha(f)
        assert support[it['group']-100]['source']==sig
        rows=[json.loads(x)for x in f.open('rb')if b'"sent":' in x]
        q=it['q'];n=len(q)
        assert np.allclose(q,np.asarray([r['q']for r in rows[:n]]),atol=.0001)
        sent=np.array([r['sent'][6]for r in rows[:n]])
        ma=np.array([r['gripper_at_image']['current_ma']for r in rows[:n]])
        c,k,op,old=it['marks'][:4]
        pressure=int(np.flatnonzero((sent==5)&(ma< -800)&(q[:,6]<16))[0])
        assert c<pressure and 0<=pressure-k<=10
        arm=fk(q[:,:6])[0]
        advance=int(np.flatnonzero((np.arange(n)>=pressure)&(arm[:,1]<arm[pressure,1]-4.))[0])
        # End of a brief stabilization interval in the supervision. The model
        # still sees exactly the same eight observations without these events.
        stable=min(advance,pressure+2)
        clear=next((j for j in range(op,n)if q[j,6]>=50. or arm[j,2]-arm[op,2]>8.),n)
        report.append(dict(group=it['group'],tag=key,source=sig,landmarks=[c,k,pressure,stable,op,old,clear]))
        for mode in range(5):
            for m,l,r in [(2,max(c,pressure-8),stable),(3,op,clear)]:
                ix=np.arange(l,r,dtype=int);ix=ix[it['ok'][ix]&it['valid'][ix]]
                if not len(ix):continue
                h=it['hist'][ix].copy()
                vis=it['vis'][ix].reshape(-1,8,2,512).float().clone()
                if mode:
                    cnt=len(ix);sign=(-1)**mode
                    e=np.c_[sign*rng.uniform(1.,31.,cnt),rng.uniform(-9,9,cnt),
                       rng.uniform(-18,10,cnt)if m==2 else rng.uniform(-52,8,cnt),
                       np.deg2rad(rng.uniform(-6,6,(cnt,2))),np.deg2rad(rng.uniform(-46,11,cnt))]
                    base=h[:,-1,:6].astype(float)
                    dq=inverse(base,e);dq+=inverse(base+dq,e-geom(base,base+dq))
                    trend=np.c_[rng.uniform(-7,7,(cnt,3)),np.deg2rad(rng.uniform(-5,5,(cnt,3)))]
                    h[:,:,:6]+=dq[:,None]+inverse(base+dq,trend)[:,None]*np.linspace(-1,0,8)[None,:,None]
                    if mode>=3:
                        alt=np.maximum(ix-rng.integers(1,6,cnt),c)
                        vis[:,:,1].lerp_(it['vis'][alt].reshape(-1,8,2,512)[:,:,1].float(),.43)
                out.append((h,vis,q[ix,:6],it['future'][ix,:6],m,mode))
    save(sp+'_events.json',report)
    return out
@torch.inference_mode()
def run(net,layers,sp):
    enc,scale,bias=layers
    lang=inc.cached(3,sp)['feature'][:1,0].cuda()
    groups=times(sp)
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
    path=sp+'_pressure';pt(path+'.pt',g)
    meta=dict(sha=sha(D/(path+'.pt')),groups=torch.bincount(g['code']).tolist())
    save(path+'.json',meta)
    print(sp,meta,flush=True)
if __name__=='__main__':
    init()
    net=decoder();layers=state_layers()
    for sp in ('train','val'):run(net,layers,sp)
    assert unchanged()
