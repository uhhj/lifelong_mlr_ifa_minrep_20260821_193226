"""Replay only after locking both heads. No motor or policy station writes."""
import sys,copy
from pathlib import Path
folder=Path(sys.argv.pop(1))
sys.path.insert(0,str(folder))
from replay import CacheCore, PROFILES, loadcase, xyz
from jaw import *
import cv2
from functools import lru_cache

@torch.no_grad()
def classify(net,heads,base,rows):
    res={}
    for mode,(head,mu,sd) in heads.items():
        buf=[]
        for i in range(0,len(rows),128):
            x=features(net,base[i:i+128],rows[i:i+128],mode=='no_width')
            buf.append(head((x-mu)/sd).sigmoid())
        res[mode]=torch.cat(buf).cpu().numpy()
    return res

def locked():
    r=read(HERE/'selection.json')
    assert all(sha(HERE/f'{m}.pt')==r['models'][m]['sha256'] for m in MODES)
    return {m:head_from(HERE/f'{m}.pt')for m in MODES}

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
    heads=locked()
    prof=copy.deepcopy(next(v for v in PROFILES.values()if v.get('incremental_i2') and v['epoch']==1))
    prof.update(epoch=15,updates=6855,checkpoint=str(CP.relative_to(station.parent)),sha256=PIN)
    core=CacheCore(prof)
    net=original()
    data={};records=[]
    resume=HERE/'field_manifest.json'
    if resume.exists():
        checkpoint=read(resume)
        assert checkpoint['selection']==sha(HERE/'selection.json')
        saved=np.load(HERE/'field_private.npz')
        for i,row in enumerate(checkpoint['rows'][:3]):
            assert row['sha256']==sha(cases[i]) and row['arm_tip_error_mm']==0
            records.append(row)
            for name in ['q','g','t','base']+MODES:
                data[f'{name}{i}']=saved[f'{name}{i}']
    for i,p in enumerate(cases):
        if i<len(records):continue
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
        for m in MODES:data[f'{m}{i}']=results[m]
        if i>=3:
            k,r,l,s=(np.flatnonzero(np.diff(g))+1)[:4]
            fixed=q.clone()
            for j in (r,s):
                for z in range(j,j+45):
                    mask=torch.tensor(np.array(h[z]['history'])>=h[j]['stamp'],device='cuda')
                    fixed[z,mask,6]=q[j,-1,6]
            assert torch.equal(fixed[:,:,:6],q[:,:,:6])
            test=classify(net,heads,x,fixed)
            row['blind_error']=float(abs(test['no_width']-results['no_width']).max())
            assert row['blind_error']==0
            for m in MODES:data[f'{m}_fixed{i}']=test[m]
            for j in (r,s):data[f'base_fixed{i}_{j}']=fz[f'f15_{i}_{j}']
        records.append(row)
        print(row,flush=True)
        np.savez('field_private.npz',**data)
        write('field_manifest.json',dict(rows=records,selection=sha(HERE/'selection.json')))
    check()
    print('done')
if __name__=='__main__':main()
