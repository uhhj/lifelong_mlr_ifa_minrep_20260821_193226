"""Frozen single-window counterfactual probes. No robot or camera device access."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from audit import *
import cv2
import torch
from mlr_ifa_policy import MLRPredictor

def tensor(f,h):
    def decode(item):
        rgb=cv2.cvtColor(cv2.imread(str(f.with_suffix('')/item['images']['model'])),cv2.COLOR_BGR2RGB)
        return np.stack(np.split(rgb,2,axis=1)).transpose(0,3,1,2)
    return np.stack([decode(v) for v in h['window']]),np.array(h['plan']['state_rows'],np.float32)

@torch.inference_mode()
def run(e):
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.45)
    model=MLRPredictor(trial(1)[0][0]['policy'])
    def predict(pix,state,width=None):
        u=state.copy()
        if width is not None:
            u[:,6]=width
        base=u[-1].astype(float)
        u[:,6]*=.001
        model.rgb[0].copy_(torch.from_numpy(np.ascontiguousarray(pix)))
        model.obs[0].copy_(torch.from_numpy(u))
        model.graph.replay()
        return base + model.values[0,:7].cpu().numpy().astype(float)*model.units
    out=[]
    for i in range(1,5):
        r,x,q,p,s,m,f=trial(i)
        task='I1' if i>2 else 'B1'
        if task=='I1':
            model=MLRPredictor(r[0]['policy']) if i==3 else model
        t=elapsed(x,r)
        ids=np.where((t>=1.3)&(t<=3.65)&(s[:,6]==70))[0]
        if task=='I1':
            ids=np.r_[ids,change(s)[0]]
        h=inputs(f)
        data=[]
        for j in ids:
            pix,state=tensor(f,h[x[j]['stamp']])
            assert np.max(abs(predict(pix,state)-p[j]))<1e-5
            data.append([predict(pix,state,w)[6] for w in (None,61.6,65,70)])
        def stats(a):
            first=np.where(a<50)[0]
            return dict(min_mm=rnd(a.min(),2),n_close=len(first),
                        first_s=rnd(t[ids[first[0]]],3) if len(first) else None)
        out.append(dict(id=i,n=len(ids),results=[stats(a) for a in np.array(data).T]))
    return out
if __name__=='__main__':
    show(run(31))
