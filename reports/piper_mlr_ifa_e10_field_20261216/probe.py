"""Optional offline GPU diagnostic, no hardware I/O. Run next to audit.py with the console as cwd."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from audit import *
import torch
import cv2
from mlr_ifa_policy import MLRPredictor, _PointHead

def all_modes(self,features):
    means,_,raw=self.head.forward_fn(features.expand(10,-1).contiguous())
    logits=raw-raw.logsumexp(dim=-1,keepdim=True)
    return torch.cat([means.flatten(1),logits],1)[:1]

def test(task,kind,targets):
    if kind=='pull':
        return (fk(targets[:,:6])[0][:,1]-base[1]) < -1
    if kind=='reach':
        return targets[:,6]<50
    return targets[:,6]>=50

@torch.inference_mode()
def replay():
    global base
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.55)
    _PointHead.forward=all_modes
    model=MLRPredictor(trial(1)[0][0]['policy'])
    result=[]
    def decode(rgb,state,tag):
        model.rgb[0].copy_(torch.from_numpy(np.ascontiguousarray(rgb.transpose(0,1,4,2,3))))
        model.tag.fill_(tag)
        u=state.copy()
        u[:,6]*=.001
        model.obs[0].copy_(torch.from_numpy(u))
        model.graph.replay()
        v=model.values[0].cpu().numpy().astype(float)
        goals=state[-1]+v[:35].reshape(5,7)*model.units
        probs=np.exp(v[35:])
        return goals,probs,int(v[35:].argmax())
    for i in range(1,14):
        r,x,q,p,s,m,f=trial(i)
        tag=r[0]['policy']['task_index']
        task=r[0]['policy']['task']
        t=elapsed(x,r)
        z=fk(q[:,:6])[0]
        a=inputs(f)
        kind,idx,w=phase(task,z,s,t)
        data=[]
        for j in idx:
            h=a[x[j]['stamp']]
            def img(item):
                pix=cv2.imread(str(f.with_suffix('')/item['images']['model']))
                return np.stack(np.split(cv2.cvtColor(pix,cv2.COLOR_BGR2RGB),2,axis=1))
            rgb=np.stack([img(item) for item in h['window']])
            state=np.array(h['plan']['state_rows'],np.float32)
            base=z[j]
            g,prob,k=decode(rgb,state,tag)
            assert np.allclose(g[k],p[j],atol=1e-5,rtol=0), (i,j,np.max(abs(g[k]-p[j])))
            success=test(task,kind,g)
            alternate=state.copy()
            alternate[:,6]=w
            b,_,l=decode(rgb,alternate,tag)
            by_width=test(task,kind,b)[l]
            by_mean=test(task,kind,np.average(g,weights=prob,axis=0)[None,:])[0]
            data.append([success[k],prob[success].sum(),by_width,by_mean,g[k,6],b[l,6],prob[k]])
        d=np.asarray(data)
        result.append(dict(id=i,n=len(idx),phase=kind,matched=int(len(d)),chosen=int(d[:,0].sum()),
                           mean_mass=rnd(d[:,1].mean(),5),constant_width_mm=rnd(w,2),
                           by_width=int(d[:,2].sum()),by_expectation=int(d[:,3].sum()),
                           mean_top_weight=rnd(d[:,6].mean(),4),median_raw_mm=rnd(np.median(d[:,4])),
                           median_changed_mm=rnd(np.median(d[:,5]))))
    return result
if __name__=='__main__':
    show(replay())
