"""Extra regression test for active closure. All image and joint observations remain archived."""
from optimize import *
from archived import get_logs, boundaries, PREV
import cv2,copy
from functools import lru_cache
@torch.inference_mode()
def prepare(s,paths):
    src.ch.setup()
    audit(s)
    ctx=init_stage(s)
    sys.path.insert(0,str(PREV))
    from replay import PROFILES,CacheCore
    prof=copy.deepcopy(next(p for p in PROFILES.values() if p.get('incremental_i2') and p['epoch']==1))
    prof.update(epoch=15,updates=6855,checkpoint=str(CP.relative_to(s.parent)),sha256=PIN)
    core=CacheCore(prof);net=src.ch.original()
    logs=[]
    for i,a,h in get_logs(paths):
        directory=paths[i].with_suffix('')
        @lru_cache(maxsize=64)
        def rgb(n):
            return np.stack(np.hsplit(cv2.cvtColor(cv2.imread(str(directory/n)),cv2.COLOR_BGR2RGB),2))
        db=database(i,True)
        n=len(a)
        obs=np.array([e['plan']['state_rows']for e in h],np.float32)
        q=obs.copy()
        picks=boundaries(array(db['cmd']))
        probes=[]
        for order,j in enumerate(picks[:1] if i<3 else picks[:5]):
            end=min(j+45,n,int(picks[order+1]) if i>=3 and order<4 else n)
            for k in range(j,end):
                mask=np.array(h[k]['history'])>=h[j]['stamp']
                q[k,mask,6]=obs[j,-1,6]
            change=(obs[j:end,-1,6]-obs[j,-1,6])*(1 if order%2 else -1)
            probes.append(dict(order=order,start=int(j),span=int(end-j),rise=field.first(change>=1.)))
        assert np.array_equal(q[:,:,:6],obs[:,:,:6])
        path=ROOT/f'frozen_{i}.pt'
        if path.exists():
            # Re-use a completed pass only if the reconstructed measurement
            # windows, visual feature channels and stage cues remain identical.
            cached=load(path)
            raw=torch.as_tensor(q).float().clone()
            raw[:,:,6]*=.001
            assert torch.equal(raw.reshape(n,56),cached['x'][:,-56:])
            assert torch.equal(cached['x'][:,512:-56],db['x'][0,:,1542+512:-56].cpu())
            assert torch.equal(cached['stage'][:,:6],db['stage'][0,:,:6].cpu())
            for p in probes:
                if p['order']%2:
                    sl=slice(p['start'],p['start']+p['span'])
                    assert torch.allclose(cached['x'][sl],db['x'][1,sl,-2616:].cpu(),atol=1.e-5)
            logs.append(dict(i=i,probes=probes,reencode_max=None,n=n,arm=digest(array(db['arm'])),hash=sha(path)))
            print('cache verified',i,n,flush=True)
            continue
        tokens=[];wr=[];out=[]
        for k,entry in enumerate(h):
            pix=np.stack([rgb(v['images']['model']) for v in entry['window']])
            if k==0:first=pix[:,0].transpose(0,3,1,2)
            wr.append(pix[-1,1].transpose(2,0,1))
            query=dict(q=entry['q'],state_rows=entry['plan']['state_rows'])
            out.append(core.predict_window(pix,query,entry['history'],list(range(8))))
            tokens.append(core.frozen[0].view(8,4,512).clone())
        y=np.asarray(out)
        assert np.array_equal(y[:,:6],array(db['arm']))
        stage=src.make_stages(ctx,[first],np.stack(wr),obs,[(np.arange(n),None,None)])
        tokens=torch.stack(tokens)
        full=src.reencode(net,tokens,np.arange(n),obs)
        diff=float((full-db['x'][0,:,-2616:].cpu()).abs().max())
        assert diff<1e-5
        shocked=src.reencode(net,tokens,np.arange(n),q)
        stages=stage(q)
        for p in probes:
            if p['order']%2:
                sl=slice(p['start'],p['start']+p['span'])
                assert torch.allclose(shocked[sl],db['x'][1,sl,-2616:].cpu(),atol=1.e-5)
                assert torch.allclose(stages[sl],db['stage'][1,sl].cpu(),atol=1.e-5)
        hsh=private('frozen_'+str(i),dict(x=shocked,stage=stages))
        logs.append(dict(i=i,probes=probes,reencode_max=diff,n=n,arm=digest(y[:,:6]),hash=hsh))
        print(i,n,probes,flush=True)
    audit(s)
    save('probe_index',dict(logs=logs,source=sha(Path(__file__)),index=sha(A4DIR/'field_index.json')))
    print('done')
if __name__=='__main__':prepare(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
