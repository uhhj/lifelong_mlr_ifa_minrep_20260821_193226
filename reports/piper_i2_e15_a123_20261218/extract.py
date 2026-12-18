"""Reconstruct the eight archived windows using a single verified, frozen E15."""
from demonstrations import *
from functools import lru_cache

def audit_run(s):
    station_audit(s)
    assert sha(archived.PREV/'replay.py')=='2e0fd693d365a5072b36f086bdc3dcaa91f8105a3639029c971f812b5d4234a5'
    assert sha(archived.COMBO/'phases_private.npz')=='7b4e99e5b3254b3edbb0cfaa7843c82b80a30cf213a9820bbc31d54de18685ba'
    return verify_lock()

@torch.inference_mode()
def build(s,paths):
    ch.setup()
    signed=audit_run(s)
    assert len(paths)==8
    stage=init_stage(s)
    sys.path.insert(0,str(archived.PREV))
    from replay import PROFILES,CacheCore,xyz
    import cv2
    prof=copy.deepcopy(next(p for p in PROFILES.values() if p.get('incremental_i2') and p['epoch']==1))
    prof.update(epoch=15,updates=6855,checkpoint=str(CP.relative_to(s.parent)),sha256=PIN)
    core=CacheCore(prof);net=ch.original();head=ch.selected()
    assert not any(p.requires_grad for p in net.parameters())
    baseline=np.load(CHAIN/'field_private.npz')
    refs=np.load(archived.PREV/'local_results.npz')
    route=np.load(archived.COMBO/'phases_private.npz')
    results=[]
    for i,a,h in archived.get_logs(paths):
        folder=paths[i].with_suffix('')
        @lru_cache(maxsize=48)
        def rgb(n):
            bgr=cv2.imread(str(folder/n))
            return np.stack(np.hsplit(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),2))
        tokens=[];out=[];wrist=[]
        for j,obs in enumerate(h):
            pixels=np.stack([rgb(u['images']['model'])for u in obs['window']])
            if j==0:first=pixels[:,0].transpose(0,3,1,2)
            wrist.append(pixels[-1,1].transpose(2,0,1))
            query=dict(q=obs['q'],state_rows=obs['plan']['state_rows'])
            pred=core.predict_window(pixels,query,obs['history'],list(range(8)))
            tokens.append(core.frozen[0].view(8,4,512).clone())
            out.append(pred)
        n=len(a);out=np.asarray(out)
        assert out.shape==(n,7) and np.isfinite(out).all()
        g=baseline[f'g{i}']
        e=archived.boundaries(g)
        tm=baseline[f't{i}']
        width=baseline[f'q{i}']
        obs=np.array([v['plan']['state_rows'] for v in h],np.float32)
        assert np.allclose(width,obs[:,-1,6],atol=1e-4)
        assert np.max(np.abs(tm-(np.array([v['stamp']for v in a])-a[0]['stamp'])/1e9))<1e-6
        diff=float(abs(out[:,6]-baseline[f'base{i}']).max())
        assert diff<1e-5
        info=dict(index=i,window=paths[i].name[9:15],length=n,log=sha(paths[i]),
            inputs=sha(folder/'inputs.jsonl'),width_error=diff,arm_sha=digest(out[:,:6]))
        if i<4:
            delta=xyz(out)-refs[f'x{i}'][:n]
            info['fk_error']=float(abs(delta-refs[f'e15_{i}'][:n]).max())
            assert info['fk_error']<1e-5
        stage_features=make_stages(stage,[first],np.stack(wrist),obs,[(np.arange(n),None,None)])
        fixed=obs.copy()
        routes=np.stack([route[str(i)]]*2)
        if i>=3:
            for j in e[1:4:2]:
                for u in range(j,j+45):
                    mask=np.array(h[u]['history'])>=h[j]['stamp']
                    fixed[u,mask,6]=obs[j,-1,6]
                routes[1,j:j+45]=route[f'{i}_{j}'][:45]
        assert np.array_equal(fixed[:,:,:6],obs[:,:,:6])
        base=torch.stack(tokens)
        X=[];F0=[]
        for v,q in enumerate([obs,fixed]):
            xx=reencode(net,base,np.arange(n),q)
            pp=branches(head,xx.cuda())
            key=f'chain_fixed{i}' if v and i>=3 else f'chain{i}'
            err=float(abs(pp-baseline[key]).max())
            assert err<1e-5
            info['A0_error' if v==0 else 'A0_fixed_error']=err
            X.append(xx);F0.append(stage_features(q))
        data=dict(x=torch.stack(X),stage=torch.stack(F0),
             times=torch.tensor(tm,dtype=torch.float32),cmd=torch.tensor(g),width=torch.tensor(width),
             route=torch.tensor(routes,dtype=torch.long),arm=torch.from_numpy(out[:,:6].copy()))
        info['private_hash']=private('field_'+str(i),data)
        results.append(info)
        print(i,n,diff,info['A0_error'],flush=True)
    assert sum(x['length']for x in results)==3913 and audit_run(s)==signed
    dump('field_index',dict(lock=signed,logs=results))
    print('done',flush=True)
if __name__=='__main__':
    s,train,*paths=map(Path,sys.argv[1:])
    assert train==INC
    build(s,paths)
