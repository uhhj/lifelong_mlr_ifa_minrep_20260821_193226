"""Materialize partition-safe eight-frame indices and real pre-motion feedback."""
from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'mlr_ifa_b1_i1_drawer_20261214'))
from inputs import *
PARENT='ea590e31fb1186788286cec6d23324e1945d946e99bfc5f6b6de0457a215e1d5'
I2=DIAG/'i2_ode_wrist_20261216/cache'
CACHES=CACHE+[I2]
TASK_NAMES=NAMES+['I2']
def save(name,data):
    part=OUT/(name+'.part')
    part.write_text(json.dumps(data,allow_nan=False,indent=1,ensure_ascii=False)+'\n')
    os.replace(part,OUT/name)
import numpy as np

def signature(x):return hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()

def main():
    used=set()
    outputs={}
    stats={}
    for j,(task,cache,source) in enumerate(zip(TASK_NAMES,CACHES,SOURCES+[I2])):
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
        assert summary['train']['rows']==[11063,10330,10166,22135][j]
        print(task,[(s,v['rows'],v['windows'],v['masked']) for s,v in summary.items()])
        stats[task]=summary
        outputs[task+'_extra']=extra.reshape(-1,7)
    assert len(used)==264
    cfg=read(ROOT/'run_config.json')
    assert sha(ROOT/'ep009.pt')==PARENT
    assert all(sha(ROOT/n)==h for n,h in cfg['implementation'].items())
    assert sha(ROOT/'windows.npz')==cfg['index_sha']
    assert sha(ROOT/'index.json')==cfg['input']['index']
    assert sha(ROOT/'inputs.json')==cfg['source_pins']
    orig=np.load(ROOT/'windows.npz')
    assert all(np.array_equal(orig[k],outputs[k]) for k in orig.files)
    assert sha(I2/'selection.json')==read(I2/'metadata.json')['dataset_manifest_sha256']
    assert sha(I2/'selection.json')=='94c948780e2bbe729bede1aebcd45442a5927a766bf96eca3032d24b33e777dc'
    audits=read(I2.parent/'audit/source_fingerprints.json')
    looked={a['episode']:a for a in audits}
    for e in eps:
        i=e['episode_id']
        root=TOOLS/'recordings'/i
        assert sha(root/'alignment.jsonl')==looked[i]['alignment_sha256']
        assert sha(root/'episode_summary.json')==looked[i]['summary_sha256']
        rec=read(root/'episode_summary.json')
        assert rec['task']=='I2' and rec['outcome']=='success'
    pins=read(ROOT/'inputs.json')
    digests={}
    for name,folder in zip(TASK_NAMES,CACHES):
        digests[name]={f:sha(folder/f) for f in pins['data']['B1']['cache']}
        if name!='I2': assert digests[name]==pins['data'][name]['cache']
        print('verified',name,flush=True)
    save('registry.json',dict(parent=PARENT,selection=sha(I2/'selection.json'),sources=digests))
    np.savez(OUT/'windows.npz',**outputs)
    save('index.json',dict(splits=stats,unique_episodes=len(used),index_sha=sha(OUT/'windows.npz')))
if __name__=='__main__':main()
