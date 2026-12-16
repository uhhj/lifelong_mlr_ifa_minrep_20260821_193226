"""Replay archived E10 inputs, without CAN, USB or camera access.
Run from the policy console working directory. Output files stay private.
"""
import sys, time, gc, json, hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch
import cv2
import numpy as np
from mlr_ifa_policy import MLRPredictor
from audit import FILES, V, trial, inputs

OUT=Path(__file__).resolve().parent
EPOCHS=[10,4,7,13,16,19,22,28,31,40]

def save(name,d):
    tmp=OUT/(name+'.part')
    tmp.write_text(json.dumps(d,indent=2)+'\n')
    tmp.replace(OUT/name)

def dataset():
    images=[]
    indices=[]
    states=[]
    tags=[]
    orig=[]
    spans=[]
    digest=hashlib.sha256()
    for i in range(1,14):
        r,x,q,p,s,m,f=trial(i)
        assert r[0]['policy']['epoch']==10
        tag=r[0]['policy']['task_index']
        cache={}
        samples=inputs(f)
        spans.append(len(x))
        for step,j in enumerate(x):
            sample=samples[j['stamp']]
            plan=sample['plan']
            assert plan['ready'] and not plan['missing_state_indices']
            assert plan['task']==r[0]['policy']['task']
            assert len(sample['window'])==8 and sample['history'][-1]==j['stamp']
            window=[]
            for view in sample['window']:
                path=view['images']['model']
                if path not in cache:
                    pic=cv2.cvtColor(cv2.imread(str(f.with_suffix('')/path)),cv2.COLOR_BGR2RGB)
                    pix=np.stack(np.split(pic,2,axis=1)).transpose(0,3,1,2).copy()
                    assert pix.shape==(2,3,144,192)
                    digest.update(pix)
                    cache[path]=len(images)
                    images.append(pix)
                window.append(cache[path])
            indices.append(window)
            states.append(plan['state_rows'])
            orig.append(p[step])
            tags.append(tag)
    assert len(indices)==1898
    a,b,c=np.array(indices,np.int64),np.array(states,np.float32),np.array(tags,np.int64)
    for arr in (a,b,c):
        digest.update(arr)
    return np.stack(images),a,b,c,np.array(orig),spans,digest.hexdigest()

@torch.inference_mode()
def epoch(ep,ds,inv):
    t=time.time()
    images,idx,states,tags,original,spans,sha=ds
    meta=trial(1)[0][0]['policy'].copy()
    name='ep%03d.pt'%(ep-1)
    meta.update(checkpoint=str(Path(meta['checkpoint']).with_name(name)),sha256=inv['checkpoints'][name],
                epoch=ep,updates=2696*ep)
    model=MLRPredictor(meta)
    obs=states.copy()
    obs[:,:,6]*=.001
    result=[]
    for n,(win,s,k) in enumerate(zip(idx,obs,tags)):
        model.rgb[0].copy_(torch.from_numpy(images[win]))
        model.obs[0].copy_(torch.from_numpy(s))
        model.tag.fill_(int(k))
        model.graph.replay()
        values=model.values[0].cpu().numpy().astype(np.float64)
        result.append(states[n,-1].astype(float)+model.units*values[:7])
        if n%500==499:
            print(ep,n+1,round(time.time()-t,2),flush=True)
    y=np.array(result)
    assert y.shape==original.shape and np.isfinite(y).all()
    detail=dict(epoch=ep,weights_sha256=meta['sha256'],input_sha256=sha,n=len(y),
                steps=spans,seconds=round(time.time()-t,2),peak_alloc_mib=round(torch.cuda.max_memory_allocated()/1048576))
    if ep==10:
        detail.update(max_diff=float(abs(y-original).max()),
                      switch_diff=int(((y[:,6]<50)!=(original[:,6]<50)).sum()))
        assert detail['max_diff']<1e-5,detail
    dest=OUT/('private_%03d.npz'%ep)
    np.savez(dest,y=y,spans=spans)
    detail.update(output_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    save('check_%03d.json'%ep,detail)
    print(ep,'complete',detail['seconds'],flush=True)

if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.65)
    inv=json.loads((V/'inventory.json').read_bytes())
    ds=dataset()
    print('ready',len(ds[0]),len(ds[1]),flush=True)
    for ep in EPOCHS:
        if (OUT/('check_%03d.json'%ep)).exists():
            continue
        epoch(ep,ds,inv)
        gc.collect()
        torch.cuda.empty_cache()
    print('complete',flush=True)
