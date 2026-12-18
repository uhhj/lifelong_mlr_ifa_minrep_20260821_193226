"""Replay only after locking both heads. No motor or policy station writes."""
import sys,copy
from pathlib import Path
folder=Path(sys.argv.pop(1))
sys.path.insert(0,str(folder))
from replay import CacheCore, PROFILES, loadcase, xyz
from chain_utils import *
import cv2
from functools import lru_cache

@torch.no_grad()
def classify(net,heads,base,rows):
    result={m:[]for m in heads}
    for i in range(0,len(rows),128):
        x=features(net,base[i:i+128],rows[i:i+128],False)
        result['chain'].append(torch.from_numpy(branches(heads['chain'],x)))
        result['new'].append(torch.from_numpy(branches(heads['new'],x)))
        result['three'].append(infer(heads['three'],x))
        head,mu,sd=heads['full']
        result['full'].append(head((x-mu)/sd).sigmoid())
    return {k:torch.cat(v).cpu().numpy()for k,v in result.items()}

@torch.inference_mode()
def main():
    setup();cv2.setNumThreads(1)
    station,train,*cases=map(Path,sys.argv[1:])
    assert train==INC and len(cases)==8
    ref=folder.parent/'i2_width_delta_20261217'
    mf=read(folder/'manifest.json')
    assert sha(folder/'replay.py')==read(ref/'audit.json')['helper']
    assert sha(ref/'widths_private.npz')=='82ad9973e88871396980f7b15a9c3f5ecceec589b6a43f8c829c75edc4146448'
    fz=np.load(ref/'widths_private.npz')
    orig=np.load(folder/'local_results.npz')
    def check():
        assert all(sha(station/k)==v for k,v in mf['station'].items())
        assert sha(CP)==PIN==mf['epochs']['15']['hash']
        assert [sha(p)for p in cases]==mf['logs'][:3]+[a['log']for a in read(ref/'audit.json')['logs']]
        assert [sha(p.with_suffix('')/'inputs.jsonl')for p in cases]==mf['inputs'][:3]+[a['inputs']for a in read(ref/'audit.json')['logs']]
    check()
    assert sha(OLD/'field_private.npz')=='5b22e9e74e7486e5784412891e69225ffccfbe1e2f618aab709363e6306be7fa'
    historic=np.load(OLD/'field_private.npz')
    assert sha(PARENT/'field_private.npz')=='68695fc469bb685f7ee208aeec1b0e8caa66b39fb8c51abba87926c8f2dab9c0'
    previous=np.load(PARENT/'field_private.npz')
    heads={'chain':selected(),'new':locked_head(),'three':locked(),'full':head_from(JAW/'full.pt')}
    prior=np.load(JAW/'field_private.npz')
    assert sha(JAW/'full.pt')==read(JAW/'verification.json')['files']['full.pt']
    assert sha(JAW/'field_private.npz')==read(JAW/'verification.json')['files']['field_private.npz']
    prof=copy.deepcopy(next(v for v in PROFILES.values()if v.get('incremental_i2') and v['epoch']==1))
    prof.update(epoch=15,updates=6855,checkpoint=str(CP.relative_to(station.parent)),sha256=PIN)
    core=CacheCore(prof)
    net=original()
    data={};records=[]
    for i,p in enumerate(cases):

        a,h,root=loadcase(p)
        n=len(a)
        assert len(fz[f'g{i}'])==len(a)
        @lru_cache(maxsize=32)
        def rgb(name):
            im=cv2.imread(str(root/name))
            return np.stack(np.hsplit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),2))
        buf=[];out=[]
        for obs in h:
            frames=np.stack([rgb(f['images']['model'])for f in obs['window']])
            query=dict(q=obs['q'],state_rows=obs['plan']['state_rows'])
            pred=core.predict_window(frames,query,obs['history'],list(range(8)))
            buf.append(core.frozen[0].view(8,4,512).clone())
            out.append(pred)
        out=np.array(out)
        g=data[f'g{i}']=fz[f'g{i}'][:n]
        data[f't{i}']=fz[f't{i}'][:n]
        data[f'q{i}']=fz[f'q{i}'][:n]
        data[f'base{i}']=out[:,6]
        reference=fz[f'w15_{i}']
        err=max(abs(out[:len(reference),6]-reference))
        assert err<1e-5
        row=dict(n=n,window=p.name[9:15],sha256=sha(p),base_mm_error=float(err))
        if i<4:
            v=xyz(out)-orig[f'x{i}'][:n]
            row['arm_tip_error_mm']=float(abs(v-orig[f'e15_{i}'][:n]).max())
            assert row['arm_tip_error_mm']<1e-5
        x=torch.stack(buf)
        q=torch.tensor(np.array([obs['plan']['state_rows'] for obs in h]),device='cuda',dtype=torch.float32)
        results=classify(net,heads,x,q)
        assert torch.isfinite(x).all()
        row['a_error']=float(abs(results['full']-prior[f'full{i}']).max())
        row['all_width_error']=float(abs(out[:,6]-prior[f'base{i}']).max())
        assert row['a_error']<1e-5 and row['all_width_error']<1e-5
        row['old_error']=float(abs(results['three']-historic[f'three{i}']).max())
        assert row['old_error']<1e-5
        row['parent_error']=float(abs(results['new']-previous[f'new{i}']).max())
        assert row['parent_error']<1e-5
        data[f'chain{i}']=results['chain']
        data[f'new{i}']=results['new']
        data[f'three{i}']=results['three']
        if i>=3:
            k,r,l,s=(np.flatnonzero(np.diff(g))+1)[:4]
            fixed=q.clone()
            for j in (r,s):
                for z in range(j,j+45):
                    mask=torch.tensor(np.array(h[z]['history'])>=h[j]['stamp'],device='cuda')
                    fixed[z,mask,6]=q[j,-1,6]
            assert torch.equal(fixed[:,:,:6],q[:,:,:6])
            test=classify(net,heads,x,fixed)
            row['a_fixed_error']=float(abs(test['full']-prior[f'full_fixed{i}']).max())
            assert row['a_fixed_error']<1e-5
            row['old_fixed_error']=float(abs(test['three']-historic[f'three_fixed{i}']).max())
            assert row['old_fixed_error']<1e-5
            row['parent_fixed_error']=float(abs(test['new']-previous[f'new_fixed{i}']).max())
            assert row['parent_fixed_error']<1e-5
            data[f'chain_fixed{i}']=test['chain']
            data[f'new_fixed{i}']=test['new']
            data[f'three_fixed{i}']=test['three']
        records.append(row)
        print(row,flush=True)
        np.savez('field_private.npz',**data)
        dump('field_manifest.json',dict(rows=records,selection=sha(HERE_SEQ/'selection.json')))
    check()
    print('done')
if __name__=='__main__':main()
