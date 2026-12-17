"""Restore the original I2 phase mapper with cached E15 and A outputs.
Args: console, E15 jaw job, replay13 job, then the original eight logs.
No live drivers or device access.
"""
import sys,hashlib,copy,json
from pathlib import Path
from functools import lru_cache
import cv2,torch,numpy as np
s,hd,job,*cases=map(Path,sys.argv[1:])
sys.path.insert(0,str(s))
from i2_m6 import repair
import i2_cube_m3 as cube
from i2_m6_motion import split_goal

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(r)for r in p.read_bytes().splitlines()if r]
mf=read(job/'manifest.json')
audit=read(job.parent/'i2_width_delta_20261217/audit.json')
r=read(hd/'verification.json')
assert len(cases)==8
assert sha(hd/'field_private.npz')==r['files']['field_private.npz']
assert sha(hd/'full.pt')==r['files']['full.pt']
assert sha(hd.parent/'incremental_i2_original_20261217/epoch015.pt')==r['parent']
assert [sha(p)for p in cases]==[x['sha256']for x in r['field']['rows']]
assert [sha(p.with_suffix('')/'inputs.jsonl')for p in cases]==mf['inputs'][:3]+[x['inputs']for x in audit['logs']]
assert all(sha(s/k)==v for k,v in mf['station'].items())
z=np.load(hd/'field_private.npz')
ref=np.load(job/'local_results.npz')
p=next(x for x in read(s/'profiles.json').values() if x.get('incremental_i2'))
c=p['cube_m3']
root=s.parent/c['path']
assert all(sha(root/k)==v for k,v in c['sha256'].items())
h=cube.Candidate(root)
def stage(h,src,state,close):
    if h.uv is None:
        pts=np.array([cube.top(v[0])for v in src])
        seen=pts[np.isfinite(pts).all(1)]
        h.uv=np.median(seen,axis=0)if len(seen)else h.norm['uv']
    goal=(cube.design(h.uv[None])@h.norm['beta'])[0]
    v=cube.features(src,repair(state.copy()),goal,h.history)
    features=torch.as_tensor((v-h.norm['center'])/h.norm['scale'],dtype=torch.float32)
    idx=int(h.head(features)[8:17].argmax())
    h.history.append(bool(close))
    return idx
@torch.inference_mode()
def replay():
    cv2.setNumThreads(1);torch.set_num_threads(1)
    data={};summary=[]
    for i,path in enumerate(cases):
        folder=path.with_suffix('')
        a=[v for v in rows(path)if v.get('sent')]
        hist={v['stamp']:v for v in rows(folder/'inputs.jsonl')}
        @lru_cache(maxsize=40)
        def rgb(name):
            bgr=cv2.imread(str(folder/name))
            return np.stack(np.hsplit(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),2))
        h.reset()
        q=z[f'q{i}'];w=z[f'base{i}'];g=z[f'g{i}']
        assert np.array_equal(q,[v['q'][6]for v in a]) and np.array_equal(g,[v['sent'][6]for v in a])
        assert len(w)==len(a)==len(z[f'full{i}'])
        releases=(np.flatnonzero(np.diff(g))+1)[1:4:2] if i>=3 else []
        stages=[];forks={}
        for n,v in enumerate(a):
            obs=hist[v['stamp']]
            src=np.stack([rgb(f['images']['model'])for f in obs['window']]).transpose(0,1,4,2,3)
            state=np.asarray(obs['plan']['state_rows'],np.float32)
            if n in releases:
                forks[n]=(copy.deepcopy(h),[])
            for k,(branch,out)in forks.items():
                if n<k+45:
                    frozen=state.copy()
                    frozen[np.array(obs['history'])>=a[k]['stamp'],6]=q[k]
                    out.append(stage(branch,src,frozen,z[f'base_fixed{i}_{k}'][n-k]<50))
            stages.append(stage(h,src,state,w[n]<50))
        if i<4:assert np.array_equal(stages,ref[f'e15_{i}s'])
        data[str(i)]=np.array(stages)
        for k,(_,out)in forks.items():
            assert len(out)==45
            data[f'{i}_{k}']=np.array(out)
        summary.append(len(stages))
        print(i,len(stages),flush=True)
    assert all(sha(s/k)==v for k,v in mf['station'].items())
    np.savez('phases_private.npz',**data)
    evidence=dict(n=summary,stages_exact=sum(summary[:4]),phase_hash=sha(Path('phases_private.npz')),
        widths=r['files']['field_private.npz'],A=r['files']['full.pt'],E15=r['parent'],station_unchanged=True)
    Path('check.json').write_text(json.dumps(evidence,indent=1)+'\n')
if __name__=='__main__':replay()
