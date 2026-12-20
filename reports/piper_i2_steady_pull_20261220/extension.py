"""Add slow-release and lateral-offset training probes, offline only. No actuator rules."""
from features import *
@torch.inference_mode()
def extend(sp,net,layers):
    chunks=source(sp)
    d=concatenate(chunks)
    hist=np.concatenate([a['hist']for a in chunks]).astype('f')
    pack=inc.cached(3,sp) if sp!='test' else load(PRE/'heldout_inputs.pt')
    language=pack['feature'][:1,0].cuda()
    vis=pack['feature'][pack['index']][:,:,1:3].half()
    if sp!='test':vis=torch.cat([vis]+[a['vis'].reshape(-1,8,2,512).half()for a in chunks if a['source']])
    enc,scale,shift=layers
    with torch.autocast('cuda',dtype=torch.bfloat16):
        gain=(1+scale(language)).reshape(1,1,-1);bias=shift(language).reshape(1,1,-1)
    rng=np.random.default_rng(dict(train=4108,val=4127,test=4151)[sp])
    blocks=[]
    for kind in [8,9,10,11]:
        late=kind<=9
        sign=1. if kind in [8,10]else -1.
        selection=(d['stage']==OPEN)|((d['stage']==PULL)&(d['rel'][:,2]>=-6))
        if not late:selection=(d['stage']==APP)&(d['rel'][:,0]>=-36)&(d['rel'][:,0]<-4)&(d['src']<2)
        ix=np.flatnonzero(selection&d['ok']&d['valid'])
        n=len(ix);h=hist[ix].copy();orig=h[:,-1,:6].astype(float)
        if late:
            offset=np.column_stack([sign*rng.uniform(0,34,n),rng.uniform(-57,5,n),rng.uniform(-50,8,n),
               np.deg2rad(rng.uniform(-12,8,(n,2))),np.deg2rad(rng.uniform(-36,10,n))])
            # State perturbations model prolonged mechanical opening.
            lo=rng.uniform(8,15,n);hi=rng.uniform(0,24,n)
            h[:,:,6]=lo[:,None]+np.linspace(.25,1.,8)[None,:]*hi[:,None]
        else:
            offset=np.column_stack([sign*rng.uniform(6,23,n),rng.uniform(-3,3,n),rng.uniform(-6,9,n),
                    np.deg2rad(rng.uniform(-3,3,(n,2))),np.deg2rad(rng.uniform(-9,12,n))])
        dq=inverse(orig,offset)
        dq+=inverse(orig+dq,offset-geom(orig,orig+dq))
        h[:,:,:6]+=dq[:,None].astype('f')
        out=[]
        for k in range(0,n,128):
            v=vis[ix[k:k+128]].float().cuda()
            q=torch.from_numpy(h[k:k+128]).cuda()
            q[:,:,6]*=.001
            with torch.autocast('cuda',dtype=torch.bfloat16):
                state=(enc(q)*gain+bias).float()
                seq=torch.cat([language[None,None].expand(len(q),8,1,512),v,state.unsqueeze(-2)],2)
                out.append(net.temporal_transformer(seq.flatten(1,2))[:,-4].float().cpu())
        z=torch.cat(out)
        assert torch.isfinite(z).all()
        blocks.append(dict(q=torch.from_numpy(h[:,-1]),z=z,kind=torch.full((n,),kind),
                     row=torch.tensor(ix),stage=torch.full((n,),OPEN if late else APP)))
    data={k:torch.cat([b[k]for b in blocks])for k in blocks[0]}
    path=sp+'_supp.pt';pt(path,data)
    info=dict(n=len(data['q']),sha=sha(D/path),kinds=torch.bincount(data['kind']).tolist())
    save(sp+'_supp.json',info)
    print(sp,info,flush=True)
if __name__=='__main__':
    init()
    net=decoder();layers=state_layers()
    for sp in sys.argv[1:]:
        assert sp in ['train','val','test']
        if sp=='test':assert (D/'selected.json').exists()
        extend(sp,net,layers)
    assert unchanged()
