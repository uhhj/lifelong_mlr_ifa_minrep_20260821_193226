"""Training-only feedback augmentation. No recording data or target change."""
from optimize import *

def measured(d,mode):
    # Mimic sensor response at the 55 mm opening, with contact-limited 5 and
    # 30 mm closes. Original labels, images, views and six-axis data are kept.
    srcq=d['q']
    j=d['j']
    gap=srcq[:,6].copy()
    stamps=np.load(CACHE/'stamps_ns.npy')
    rng=np.random.default_rng(1712+mode)
    for ids,e,raw in d['es']:
        assert len(e)==5
        idx=np.unique(d['idx'][ids])
        wopen=rng.uniform(54.6,55.5)
        gap[idx]=wopen
        grip=np.median(srcq[e[1]-9:e[1],6])
        wood=np.median(srcq[e[3]-9:e[3],6])
        endpoints=np.array([wopen,np.clip(grip,8.,20.),wopen,np.clip(wood,30.5,40.),wopen,5.])
        for k,v in enumerate(e):
            region=idx[(idx>=v)&(idx<(e[k+1] if k<4 else j[ids[-1]]+1))]
            if not len(region):continue
            elapsed=(stamps[region]-stamps[v])/1e6
            close=k%2==0
            lag=(rng.uniform(55,155) if close else rng.uniform(120,420)) if mode==0 else (
                rng.uniform(255,510) if close else rng.uniform(410,885))
            travel=abs(endpoints[k+1]-endpoints[k])/rng.uniform(90.,200.)*1000
            ramp=np.clip((elapsed-lag)/max(travel,.1),0.,1.)
            gap[region]=endpoints[k]+ramp*(endpoints[k+1]-endpoints[k])
    gap+=rng.normal(0.,.09,len(gap)).astype(gap.dtype)
    q=srcq[d['idx']].copy()
    q[:,:,6]=gap[d['idx']]
    return q

@torch.inference_mode()
def augment(s):
    src.ch.setup();audit(s)
    ctx=init_stage(s);teacher=a4.reload(ctx).requires_grad_(False)
    batch,d=a4.split('train',True)
    ids=d['idx'];q=d['q'][ids].astype('f')
    im=np.load(CACHE/'images.npy',mmap_mode='r')
    pref=np.load(CACHE/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
    def top(j):return (im[j] if j<len(im) else pref[j-len(im)])[0]
    first=[np.stack([top(j) for j in ids[k[0]]])for k,e,_ in d['es']]
    phase=src.make_stages(ctx,first,im[d['j'],1],q,d['es'])
    assert torch.allclose(phase(q),batch['stage'][0].cpu(),atol=1.e-5)
    path=INC/'I2_train.pt'
    assert sha(path)==read(INC/'export.json')['I2_train']['sha256']
    token=load(path)
    rev=token['index'].numpy()
    assert np.array_equal(rev,np.unique(ids,return_inverse=True)[1].reshape(ids.shape))
    feat=token['feature'].cuda()
    net=src.ch.original()
    x0=batch['x'][0]
    assert torch.equal(src.reencode(net,feat,rev,q),x0[:,-2616:].cpu())
    print('baseline features and index OK',flush=True)
    modes=[];seq=[];stages=[]
    for mode in [0,1]:
        q1=measured(d,mode)
        assert np.array_equal(q[:,:,:6],q1[:,:,:6])
        r=src.reencode(net,feat,rev,q1)
        assert torch.equal(r[:,512:-56],x0[:,512-2616:-56].cpu())
        f=phase(q1)
        assert torch.equal(f[:,:6],batch['stage'][0,:,:6].cpu())
        stage=torch.cat([x0[:,:1542],r.cuda()],1)
        x1=torch.cat([compact(teacher,a)for a in stage.split(512)])
        assert torch.allclose(observations(x1)[:,0],torch.as_tensor(q1[:,-1,6]).cuda().float(),atol=1e-4)
        seq.append(x1.cpu());stages.append(f)
        modes.append(dict(mode=mode,observations=digest(q1),arm=digest(q1[:,:,:6]),images=digest(array(x0[:,:1536]))))
        print('variant ready',mode,flush=True)
    cache_hash=private('alternate',dict(x=torch.stack(seq),stage=torch.stack(stages)))
    plan=Plan()
    modes_before=array(plan.mode)
    new=modes_before.copy()
    # Keep the unaltered first four clips. Keep half of each earlier stress case.
    rng=np.random.default_rng(1816)
    flag=rng.random(new[:,4:].shape)<.6
    new[:,4:]=np.where(flag,rng.integers(4,6,flag.shape),new[:,4:])
    assert (new[:,:4]==0).all()
    audit(s)
    save('augment',dict(source=sha(Path(__file__)),cache_hash=cache_hash,alternate=modes,
         count=np.bincount(new.flatten()).tolist(),mode_hash=private('variant_modes',torch.from_numpy(new)),
         target=digest(d['goal']),index=plan.note['index_sha'],examples=len(q)))
    print('done')
def train_augmented(data,d,index):
    rec=read(ROOT/'augment.json')
    assert sha(Path(__file__))==rec['source']
    assert sha(ROOT/'alternate.pt')==rec['cache_hash'] and sha(ROOT/'variant_modes.pt')==rec['mode_hash']
    assert digest(d['goal'])==rec['target'] and index.note['index_sha']==rec['index']
    extra=load(ROOT/'alternate.pt')
    data={**data,**{a:torch.cat([data[a],q.cuda()],0)for a,q in extra.items()}}
    index.mode=load(ROOT/'variant_modes.pt').cuda()
    assert np.bincount(array(index.mode).flatten()).tolist()==rec['count']
    return data
if __name__=='__main__':augment(Path(sys.argv[1]))
