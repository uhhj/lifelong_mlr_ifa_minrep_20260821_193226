"""Build latent observations with the pinned E15 trunk. No field logs read here."""
from common import *

def jacobian(q):
    # Translation in mm/radian and orientation (local rotation vector) in rad/radian.
    q=np.asarray(q,np.float64)
    x,r=fk(q)
    delta=1.e-5
    xx,rr=fk(q[:,None]+np.eye(6)[None]*delta)
    dr=(np.swapaxes(r,-1,-2)[:,None]@rr)
    rv=.5*(dr-np.swapaxes(dr,-1,-2))[:,:,[2,0,1],[1,2,0]]
    return np.concatenate((xx-x[:,None],rv),-1).transpose(0,2,1)/delta

def augment_pose(q,kind,sp):
    # Synthetic feedback perturbations. The statistics are kept separate from natural frames.
    rng=np.random.default_rng(dict(train=1301,val=1477,test=1781)[sp]+kind)
    n=len(q)
    sign=1. if kind in (1,3,5,6) else -1.
    if kind in (3,4):
        roll=rng.uniform(9,19,n)*sign
        x=rng.uniform(13,28,n)*sign
    elif kind==5:
        roll=rng.uniform(-16,16,n)
        x=rng.uniform(-22,22,n)
    else:
        roll=rng.uniform(5,16,n)*sign
        x=rng.uniform(4,21,n)*sign
    z=rng.uniform(-9,12,n) if kind not in (3,6) else rng.uniform(5,20,n)
    y=rng.uniform(-6,6,n)
    j=jacobian(q)
    ang=np.deg2rad(roll)
    goal=np.stack([x,y,z,np.zeros(n),np.zeros(n),ang],1)
    # Damped inverse of the local motion map for training perturbations only.
    scale=np.array([1.,1.,1.,115.,115.,115.])
    m=scale[None,:,None]*j
    g=goal*scale
    offset=np.linalg.solve(m.transpose(0,2,1)@m+np.eye(6)*10**2,
                           m.transpose(0,2,1)@g[...,None])[...,0]
    return offset.astype('f')

def state_layers():
    from pi_policy import film
    state=nn.Sequential(nn.Linear(7,512),nn.ReLU(),nn.Linear(512,512))
    models=[]
    params=load(inc.ROOT/'ep009.pt')['params']
    for key,layer in zip(('state_encoder','state_scale','state_shift'),(state,film(512),film(512))):
        layer.load_state_dict({k[len(key)+1:]:v for k,v in params.items() if k.startswith(key+'.')},strict=True)
        models.append(layer.cuda().eval().requires_grad_(False))
    return models

def inputs(sp):
    d=index(sp)
    if sp!='test':
        pack=inc.cached(3,sp)
    else:
        pack=load(OUT/'heldout_inputs.pt')
    feat=pack['feature'].cuda()
    rows=pack['index'].long().cuda()
    assert np.array_equal(np.unique(d['ids'].ravel())[numpy(rows)],d['ids'])
    assert np.max(abs(numpy(pack['actions'])[:,:6]-(d['u']-d['q'])[:,:6]/U[:6]))<1.e-5
    assert np.array_equal(numpy(pack['mask']),d['valid'])
    q_all=np.vstack([np.load(C/'state.npy'),np.load(BASE/'windows.npz')['I2_extra']])
    d['future']=(q_all[d['end']+3,:6]-d['q'][:,:6])
    return d,feat,rows,q_all

@torch.inference_mode()
def build(net,state,sp):
    d,feat,rows,q_all=inputs(sp)
    y0=d['q']; ids=d['ids']; a=np.where(d['phase']==0)[0]
    history=q_all[ids[a]]
    enc,scale,shift=state
    with torch.autocast('cuda',dtype=torch.bfloat16):
        lang=feat[:1,0]
        gain=(1+scale(lang)).reshape(1,1,-1)
        bias=shift(lang).reshape(1,1,-1)
    def states(history):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            v=torch.from_numpy(history.astype('f')).cuda()
            v[:,:,6]*=.001
            return (enc(v)*gain+bias).float()
    parity=float((states(history[:64])-feat[rows[a[:64]],3]).abs().max())
    assert parity<=.04,parity
    def last(seq):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return net.temporal_transformer(seq.flatten(1,2))[:,-4].float()
    latent=torch.cat([last(feat[b])for b in rows.split(128)])
    assert torch.isfinite(latent).all()
    # Natural windows are left intact. The perturbed set varies feedback, aperture,
    # and wrist context over the entire eight-frame sequence.
    aug=[]
    groups=d['group']
    neighbor=np.zeros(len(rows),np.int64)
    for g in np.unique(groups):
        early=np.flatnonzero((groups==g)&(d['phase']==0))
        late=np.flatnonzero((groups==g)&(d['phase']>=4))
        av=F.normalize(feat[rows[early,-2],2])
        lv=F.normalize(feat[rows[late,-2],2])
        neighbor[early]=late[numpy((av@lv.T).argmax(1))]
    for k in range(1,7):
        off=augment_pose(y0[a,:6],k,sp)
        h=history.copy()
        h[:,:,:6]+=off[:,None,:]
        h[:,:,6]=55.
        ss=states(h)
        out=[]
        for j in range(0,len(a),128):
            sl=slice(j,j+128)
            rr=rows[a[sl]]
            obs=feat[rr].clone()
            obs[:,:,3]=ss[sl]
            if k in (3,4,5,6):
                # Adjacent phase foil from the same episode, never a test-to-train swap.
                # Interpolate camera features, keeping the label anchored to the approach.
                alt=feat[rows[neighbor[a[sl]]],2]
                w={3:.36,4:.30,5:.18,6:.55}[k]
                obs[:,:,2]=obs[:,:,2]*(1-w)+w*alt
            out.append(last(obs))
        aug.append(dict(z=torch.cat(out).cpu(),offset=torch.from_numpy(off)))
    rec=dict(z=latent.cpu(),aug=aug,ids=torch.from_numpy(a),near=torch.from_numpy(neighbor[a]),
             source_hash=sig(ids),sp=sp)
    assert all(torch.isfinite(z['z']).all() for z in aug)
    name=sp+'_latent.pt'
    pt(name,rec)
    err=[]
    if sp=='val':
        for i,z in enumerate(latent.split(128)):
            y=net.policy_head.forward_fn(z)
            goal=y[0][torch.arange(len(z)),y[2].argmax(-1)]
            err.append(numpy(goal))
        mae=float(np.abs(np.degrees((np.concatenate(err)-numpy(inc.cached(3,sp)['actions']))[:,:6]*U[:6])).mean())
        assert abs(mae-read(BASE/'history.json')[14]['val']['I2']['mae'])<.002,mae
    report=dict(split=sp,n=len(latent),approach=len(a),synthetic=6*len(a),
        sha=sha(OUT/name),state_max=parity,original_arm_mae_deg=mae if sp=='val' else None)
    save(sp+'_latent.json',report)
    print(report,flush=True)
if __name__=='__main__':
    setup();assert read(OUT/'split.json')['e15']==FROZEN
    net=decoder();state=state_layers()
    for sp in sys.argv[1:]:build(net,state,sp)
