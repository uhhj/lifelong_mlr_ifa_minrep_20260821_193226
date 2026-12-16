"""Materialize partition-safe eight-frame indices and real pre-motion feedback."""
from inputs import *
import numpy as np

def signature(x):return hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()

def main():
    used=set()
    outputs={}
    stats={}
    for j,(task,cache,source) in enumerate(zip(NAMES,CACHE,SOURCES)):
        print(task,'index')
        meta=read(cache/'metadata.json')
        assert meta['camera_order']==['overhead','wrist']
        eps=meta['episodes']
        splits=read(source/'selection.json')['splits']
        startup=read(cache/'startup.json')
        q,u,valid,gap,stamp=[np.load(cache/(k+'.npy')) for k in ['state','command','gripper_valid','gap_after','stamps_ns']]
        frames=len(q)
        assert q.shape==u.shape==(frames,7) and np.isfinite(q).all() and np.isfinite(u).all()
        assert np.load(cache/'images.npy',mmap_mode='r').shape==(frames,2,3,144,192)
        assert np.load(cache/'prefix.npy',mmap_mode='r').shape==(len(eps),7,2,3,144,192)
        owner=np.full(frames,-1,int)
        extra=np.zeros((len(eps),7,7),np.float32)
        for k,e in enumerate(eps):
            a,b=e['start'],e['stop']
            assert np.all(owner[a:b]==-1) and np.all(np.diff(stamp[a:b])>0)
            owner[a:b]=k
            assert e['episode_id']==startup[k]['episode_id']
        assert not (owner<0).any()
        summary={}
        for s in SPLITS:
            names=splits[s]['ids'] if j==1 else [x['id'] for x in splits[s]]
            assert len(names)==len(set(names))==(50 if s=='train' else 8)
            assert not set(names)&used
            used.update(names)
            which=[k for k,e in enumerate(eps) if e['episode_id'] in names]
            assert len(which)==len(names) and all(eps[k]['split']==s for k in which)
            ids,first=[np.load(source/(s+t+'.npy')).astype(np.int64) for t in ('','_first')]
            assert set(owner[ids])==set(which)
            assert len(set(ids))==len(ids) and len(set(first))==len(first)
            if j!=1:
                assert signature(ids)==meta['index_sha256'][s]
            else:
                assert which==splits[s]['rows'] and set(ids)<=set(np.load(cache/(s+'.npy')))
            # Existing 8x8 mask guarantees continuous history and future. BC uses the first action.
            assert (ids>=7).all() and (ids+7<frames).all()
            assert (owner[ids-7]==owner[ids+7]).all()
            assert not gap[ids[:,None]+np.arange(-7,7)].any()
            assert set(first)=={eps[k]['start'] for k in which if startup[k]['status']=='eligible'}
            ordinary=ids[:,None]+np.arange(-7,1)
            prefix=[]
            for pos in first:
                k=owner[pos];e=eps[k];m=startup[k]
                i=m['start_source_row']
                assert m['obs_rows_inclusive']==[i-7,i]
                raw=TOOLS/'recordings'/e['episode_id']/'alignment.jsonl'
                with raw.open() as f:
                    rr=[json.loads(next(f)) for _ in range(i+1)][-8:]
                fb=np.array([r['feedback']['joints_rad']+[r['feedback']['gripper_mm']] for r in rr],np.float32)
                assert np.allclose(fb[-1],q[pos],atol=1e-5) and np.isfinite(fb).all()
                assert all(r['target'] is None for r in rr[:-1])
                extra[k]=fb[:7]
                prefix.append([*range(frames+7*k,frames+7*k+7),int(pos)])
            windows=np.vstack([ordinary,np.array(prefix,dtype=np.int64).reshape(-1,8)])
            windows=windows[np.argsort(windows[:,-1])]
            ends=windows[:,-1]
            assert len(ends)==len(set(ends)) and (u[ends,6][valid[ends]]>=0).all()
            outputs[task+'_'+s]=windows
            summary[s]=dict(episodes=len(names),rows=sum(eps[k]['stop']-eps[k]['start'] for k in which),
                windows=len(ends),prefix=len(first),ordinary=len(ids),masked=int((~valid[ends]).sum()),
                ids_sha=hashlib.sha256('\n'.join(sorted(names)).encode()).hexdigest(),windows_sha=signature(windows))
        assert summary['train']['rows']==[11063,10330,10166][j]
        print(task,[(s,v['rows'],v['windows'],v['masked']) for s,v in summary.items()])
        stats[task]=summary
        outputs[task+'_extra']=extra.reshape(-1,7)
    assert len(used)==198
    np.savez(ROOT/'windows.npz',**outputs)
    dump('index.json',dict(splits=stats,unique_episodes=len(used),index_sha=sha(ROOT/'windows.npz')))
if __name__=='__main__':main()
