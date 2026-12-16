"""Compare recorded inputs with validation inputs. Offline, GPU, no device access to the robot."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from audit import *
import cv2
import torch
from mlr_ifa_policy import MLRPredictor

@torch.inference_mode()
def cross(views=False):
    cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.55)
    model=MLRPredictor(trial(1)[0][0]['policy'])
    from inputs import CACHE,ROOT,NAMES
    windows=np.load(ROOT/'windows.npz')
    def forward(pix,states,tag):
        model.rgb[0].copy_(torch.from_numpy(np.ascontiguousarray(pix)))
        model.tag.fill_(tag)
        u=states.astype(np.float32).copy()
        u[:,6]*=.001
        model.obs[0].copy_(torch.from_numpy(u))
        model.graph.replay()
        raw=model.values[0].cpu().numpy().astype(float)
        return states[-1].astype(float)+raw[:7]*model.units
    def hit(g,states,kind):
        if kind=='pull':
            yz=fk(np.stack([states[-1,:6],g[:6]]))[0][:,1]
            return int(yz[0]-yz[1]>1.)
        return int(g[6]<50 if kind=='reach' else g[6]>=50)
    def donors(task,kind,tag):
        assert NAMES[tag]==task
        folder=CACHE[tag]
        def load(k):
            return np.load(folder/(k+'.npy'),mmap_mode='r')
        images=load('images')
        extra=load('prefix').reshape(-1,2,3,144,192)
        states=np.vstack((load('state'),windows[task+'_extra']))
        seq=windows[task+'_val']
        count=0
        items=[]
        for ep in eps:
            if ep['task']!=task:
                continue
            q,a,p,mask,c,o,z,t=demo(ep)
            rows=seq[count:count+len(q)]
            count+=len(q)
            if not len(c):
                continue
            j=c[0]
            if kind=='release':
                j=o[o>j][0]
            elif kind=='pull':
                j=np.argmin(abs(t-t[j]-1.0))
            w=rows[j]
            pix=np.stack([images[k] if k<len(images) else extra[k-len(images)] for k in w])
            st=states[w]
            assert np.array_equal(st[-1],q[j])
            g=forward(pix,st,tag)
            assert np.max(np.abs(g-p[j]))<.04
            items.append((pix,st,hit(g,st,kind)))
        return items
    result=[]
    cache={}
    for i in range(1,14):
        r,x,q,p,s,m,f=trial(i)
        task=r[0]['policy']['task']
        tag=r[0]['policy']['task_index']
        t=elapsed(x,r)
        z=fk(q[:,:6])[0]
        kind,idx,_=phase(task,z,s,t)
        if (task,kind) not in cache:
            cache[task,kind]=donors(task,kind,tag)
        demos=cache[task,kind]
        if kind=='pull':
            j0=np.argmin(abs(t-t[change(s)[0]]-1.))
        elif kind=='release':
            j0=np.argmin(np.linalg.norm(z[:,:2]-centers[task][3:5],axis=1))
        else:
            j0=np.argmin(np.linalg.norm(z-centers[task][:3],axis=1))
        a=inputs(f)
        rows=[]
        for j in np.unique(np.clip(j0+np.array([-4,0,4]),0,len(t)-1)):
            h=a[x[j]['stamp']]
            def pic(item):
                pix=cv2.imread(str(f.with_suffix('')/item['images']['model']))
                return np.stack(np.split(cv2.cvtColor(pix,cv2.COLOR_BGR2RGB),2,axis=1)).transpose(0,3,1,2)
            fp=np.stack([pic(item) for item in h['window']])
            fs=np.array(h['plan']['state_rows'],np.float32)
            g=forward(fp,fs,tag)
            assert np.allclose(g,p[j],atol=1e-5,rtol=0)
            for dp,ds,yes in demos:
                if views:
                    top,wrist=fp.copy(),fp.copy()
                    top[:,0]=dp[:,0]
                    wrist[:,1]=dp[:,1]
                    rows.append([hit(g,fs,kind),hit(forward(top,fs,tag),fs,kind),
                                 hit(forward(wrist,fs,tag),fs,kind),yes])
                else:
                    rows.append([hit(g,fs,kind),hit(forward(dp,fs,tag),fs,kind),
                                 hit(forward(fp,ds,tag),ds,kind),yes])
        totals=np.sum(rows,axis=0)
        keys=('demo_top','demo_wrist') if views else ('demo_images','demo_state')
        result.append(dict(id=i,n=len(rows),field=int(totals[0]),demo_both=int(totals[3]),
                           donors=len(demos),**{keys[0]:int(totals[1]),keys[1]:int(totals[2])}))
    return result

if __name__=='__main__':
    show(cross('--views' in sys.argv[1:]))
