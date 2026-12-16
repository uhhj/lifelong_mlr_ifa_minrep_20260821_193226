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
    model=MLRPredictor(trial({4:5,7:6,100:7,10:11}[e])[0][0]['policy'])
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
    first=[]
    post=[]
    for i in range(5,14):
        r,x,q,p,s,m,f=trial(i)
        same=r[0]['policy']['epoch']==e
        h=inputs(f)
        pix,state=tensor(f,h[x[0]['stamp']])
        goals=np.array([predict(pix,state,w) for w in [None,47,50,52,55]])
        if same:
            assert np.max(abs(goals[0]-p[0]))<1e-5
        first.append(dict(id=i,same=bool(same),measured=rnd(q[0,6],3),widths=rnd(goals[:,6],3)))
        if e not in (10,100) or i not in (7,9,11,12):
            continue
        t=elapsed(x,r)
        j=change(s)[-1]
        indices=np.where((t>=t[j]+.50)&(t<=t[j]+1.00))[0]
        assert len(indices)
        orig=[]
        fixed=[]
        for k in indices:
            pix,state=tensor(f,h[x[k]['stamp']])
            g=predict(pix,state)
            if same:
                assert np.max(abs(g-p[k]))<1e-5
            orig.append(g)
            fixed.append(predict(pix,state,13.75))
        def stats(goals):
            goals=np.array(goals)
            z=fk(q[indices,:6])[0]
            delta=fk(goals[:,:6])[0]-z
            pull=(goals[:,6]<50)&(delta[:,1]<-1)
            return dict(out_mean=rnd(-delta[:,1].mean(),2),pull=int(pull.sum()),
                        dominant=int(sum(pull & (-delta[:,1]>abs(delta[:,0])))),
                        closed=int((goals[:,6]<50).sum()))
        post.append(dict(id=i,same=bool(same),n=len(indices),observed=stats(orig),constant=stats(fixed)))
    return dict(epoch=e,first=first,post=post)
if __name__=='__main__':
    show(run(int(sys.argv[1])))
