"""Diagnostic curriculum. Displace same-episode proprioception while leaving images intact.
Each synthetic label is an assumption about relative translation, not confirmed object contact.
"""
from recode import *
from jaw_replay import Replay,blank
from challenges import verify
CLASSES=['retreat','retreat_slow','retreat_closing','retreat_narrow','present','present_slow']
def profiles(b,rng,count):
    valid=b['valid'];q=b['q'];p=pos(q[:,-1,:6])
    findings=[]
    for eid,ep in enumerate(b['episodes']):
        k,e,r=ep.values()
        # Both current-grasp and immediately pre-contact views. At a given
        # image, spatially consistent and withdrawn examples are paired.
        good=k[(r>=e[0]+2)&(r<=e[0]+7)&valid[k]]
        near=k[(r>=e[0]-7)&(r<e[0])&valid[k]]
        assert len(good)>0 and len(near)>0
        ready=rng.choice(good,count);next_to=rng.choice(near,count)
        for j,name in enumerate(CLASSES):
            i=ready.copy()
            if j<4:i[::3]=next_to[::3]
            history=q[ready].copy()
            d=rng.uniform(-1,1,(count,3))*[16.,11.,7.]
            if j<4:d[:,1]=-rng.uniform(24.,79.,count)
            rot=np.deg2rad(rng.uniform(-1.,1.,(count,3))*[5.,6.,12.])
            history[:,:,:6]+=inverse(history[:,-1,:6],d,rot)[:,None]
            if j in (1,2,3,5):
                weight=rng.uniform(.01,.45,(count,1,1))
                history[:,:,:6]=history[:,-1:,:6]+weight*(history[:,:,:6]-history[:,-1:,:6])
            w=rng.uniform(48.,63.,(count,1))
            if j==2:
                w=w+(rng.uniform(5.,45.,(count,1))-w)*np.linspace(0,1,8)
            if j==3:w=rng.uniform(4.8,30.,(count,1))
            history[:,:,6]=(w+rng.normal(0.,.24,(count,8)))*.001
            findings.append((i,history,eid,j,ready))
    idx,h,ep,cat,ref=zip(*findings)
    ids=np.concatenate(idx);histories=np.concatenate(h)
    cat=np.repeat(cat,count);ep=np.repeat(ep,count);ref=np.concatenate(ref)
    dy=pos(histories[:,-1,:6])[:,1]-p[ref,1]
    assert valid[ids].all()and valid[ref].all()
    return ids,histories,cat,ep,dy
@torch.inference_mode()
def collect(sp,tr,r):
    b=demo(sp);tok=Tokens(b)
    verify(b,tr,tok)
    rng=np.random.default_rng(dict(train=86162,val=81744,test=97773)[sp])
    ids,h,k,owner,dy=profiles(b,rng,56 if sp=='train'else 80)
    xx=[];ff=[];zz=[]
    with torch.jit.optimized_execution(False):
        for i in range(0,len(ids),128):
            sl=slice(i,i+128);a=ids[sl]
            x,f=tr.rebuild(b['x'][0,a],b['stage'][0,a],h[sl],tok[a])
            _,_,z=r.teacher(go(x),go(f),go(b['t'][a]),blank(len(a)))
            xx.append(x);ff.append(f);zz.append(z.cpu())
    x,f,z=map(torch.cat,[xx,ff,zz])
    assert (torch.isfinite(x).all()and torch.isfinite(f).all()and torch.isfinite(z).all())
    path=sp+'_offset.pt'
    hh=pack(path,dict(x=x,stage=f,raw=z,kind=torch.from_numpy(k),source=torch.from_numpy(ids)))
    a=(z.argmax(-1)==0).numpy()
    base=load_contact(D/(read(D/'selected.json')['pick']['tag']+'_best.pt'))
    z0=z.clone()
    z0[:,0]+=torch.cat([base.step(go(u),go(v)).cpu()for u,v in zip(x.split(384),f.split(384))])
    c=(z0.argmax(1)==0).numpy()
    stats={label:dict(n=int(sum(k==j)),a23=int(sum(a[k==j])),focus=int(sum(c[k==j])),
                           displacement=np.percentile(dy[k==j],[5,50,95]).round(3))for j,label in enumerate(CLASSES)}
    save(sp+'_offset.json',dict(n=len(ids),sha=hh,sources=digest(ids),episodes=len(set(owner)),by=stats))
    print(sp,stats,flush=True)
if __name__=='__main__':
    from contact_head import load_contact
    seed()
    audit();tr=Trunk();r=Replay()
    for sp in sys.argv[1:]:
        if sp=='test':assert (D/'refit_pick.json').exists()
        collect(sp,tr,r)
    print('PASS')
