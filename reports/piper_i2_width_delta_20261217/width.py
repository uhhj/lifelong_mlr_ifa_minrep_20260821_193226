"""Replay both decoders, raw and width-held. Uses the previous replay13/replay.py and private inputs."""
import sys
from pathlib import Path
base=Path(sys.argv.pop(1))
sys.path.insert(0,str(base))
from replay import *

@torch.inference_mode()
def run_delta():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.5)
    manifest=read(base/'manifest.json')
    assert all(sha(station/k)==v for k,v in manifest['station'].items())
    assert [sha(p) for p in cases[:4]]==manifest['logs']
    assert [sha(p.with_suffix('')/'inputs.jsonl')for p in cases[:4]]==manifest['inputs']
    z=np.load(base/'local_results.npz')
    models=(7,15)
    prof=next(v for v in PROFILES.values()if v.get('incremental_i2') and v['epoch']==1)
    c=CacheCore(prof)
    data={};audit=dict(weights={},logs=[],helper=sha(base/'replay.py'))
    for e in models:
        path=train/f'epoch{e:03d}.pt'
        audit['weights'][e]=sha(path)
        assert audit['weights'][e]==manifest['epochs'][str(e)]['hash']
    def setepoch(e):
        dec=torch.load(train/f'epoch{e:03d}.pt',weights_only=True,map_location='cpu',mmap=True)['decoder']
        for k,m in [('temporal_transformer',c.net.temporal_transformer),('policy_head',c.net.policy_head.head)]:
            m.load_state_dict({n.split('.',1)[1]:v for n,v in dec.items() if n.startswith(k+'.')},strict=True)
    setepoch(7)
    for i in range(3):
        for e in models:data[f'w{e}_{i}']=z[f'e{e}_{i}w']
        data[f'q{i}']=z[f'q{i}'][:,6]
        data[f't{i}']=z[f't{i}']
        data[f'g{i}']=z[f'cmd{i}']
    def infer(h,frames,freeze=None):
        stamps=h['history']
        state=np.array(h['plan']['state_rows'],float)
        if freeze is not None:
            k,w=freeze
            state[np.array(stamps)>=k,6]=w
        query=dict(q=state[-1].tolist(),state_rows=state.tolist())
        y=c.predict_window(frames,query,stamps,[(n,n)for n in range(8)])
        return y[6]
    full=c.graph
    original=c.values
    for i,p in enumerate(cases[3:],3):
        a,h,root=loadcase(p)
        @lru_cache(maxsize=32)
        def image(name):
            im=cv2.imread(str(root/name))
            return np.stack(np.hsplit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),2))
        g=data[f'g{i}']=np.array([r['sent'][6]for r in a])
        t=data[f't{i}']=np.array([(r['stamp']-a[0]['stamp'])/1e9 for r in a])
        q=data[f'q{i}']=np.array([r['q'][6] for r in a])
        assert [int(g[j]) for j in (np.flatnonzero(np.diff(g))+1)[:5]]==[5,55,30,55,5]
        k1,r1,k2,r2,k3=(np.flatnonzero(np.diff(g))+1)[:5]
        meta=dict(window=p.name[9:15],log=sha(p),inputs=sha(root/'inputs.jsonl'),n=len(h),checks={})
        audit['logs'].append(meta)
        tests=[]
        for j in range(k3+1):tests.append(('normal',j,None))
        for k in [r1,r2]:
            for j in range(k,k+45):tests.append((str(k),j,(h[k]['stamp'],q[k])))
        frozen=[]
        for e in models:
            setepoch(e)
            if e==7:
                c.graph=full;c.values=original
            else:
                if i==3:
                    decoder_graph(c)
                    fast=c.graph;fast_out=c.values
                c.graph=fast;c.values=fast_out
            out={}
            for n,(tag,j,freeze) in enumerate(tests):
                obs=h[j]
                if e==7:
                    frames=np.stack([image(f['images']['model'])for f in obs['window']])
                else:c.frozen.copy_(frozen[n])
                val=infer(obs,frames,freeze)
                if e==7:frozen.append(c.frozen.clone())
                out.setdefault(tag,[]).append(val)
            w=data[f'w{e}_{i}']=np.array(out['normal'])
            for k in [r1,r2]:data[f'f{e}_{i}_{k}']=np.array(out[str(k)])
            meta['checks'][e]={}
            if i==3:
                diff=float(abs(w-z[f'e{e}_3w'][:len(w)]).max())
                assert diff<1e-5
                meta['checks'][e]['original_error']=diff
                for k in [r1,r2]:
                    peak=read(base/'width_test.json')[str(e)][str(k)]['peak']
                    assert round(max(out[str(k)]),3)==peak
            if e==15:
                c.graph=full;c.values=original
                diffs=[]
                for n,(tag,j,freeze) in enumerate(tests):
                    if n%19 and j not in (r1,r2,k1,k2):continue
                    obs=h[j]
                    frames=np.stack([image(f['images']['model'])for f in obs['window']])
                    off=j if tag=='normal' else j-int(tag)
                    diffs.append(abs(infer(obs,frames,freeze)-out[tag][off]))
                assert max(diffs)<1e-5
                meta['checks'][e].update(direct_n=len(diffs),direct_max=max(diffs))
            print(i,e,len(w),meta['checks'][e],flush=True)
        np.savez('widths_private.npz',**data)
        save('audit.json',audit)
    print('complete')
if __name__=='__main__':run_delta()
