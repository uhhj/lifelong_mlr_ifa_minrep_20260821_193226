"""Compare native frozen E15 mixture means on archived closure strokes.
Restrict to movement that is objectively forward in the next 6 feedback observations.
No alternative action is sent or installed.
"""
from archived import *
import torch,cv2,copy
from functools import lru_cache
station=Path(sys.argv[1])
sys.path.insert(0,str(station))
sys.path.insert(0,str(PREV))
from replay import PROFILES,inc,xyz
sys.path.insert(0,str(CHAIN))
from chain_utils import setup,audit,details

class Readout(inc.Core):
    def _prepare_step(self):
        def capture(mod,args,out):
            self.token=out[0,-4].float().clone()
        hook=self.net.temporal_transformer.register_forward_hook(capture)
        super()._prepare_step()
        hook.remove()

def assess(core,ids,gen,q,cmd,stamps,ref,bin_goal=None,span=None):
    result=[];errors=[];weights=[];width=[]
    for j in ids:
        frames,obs=gen(j)
        pred=core.predict_window(frames,obs,obs['history'],list(range(8)))
        m,_,raw=core.net.policy_head.head.forward_fn(core.token[None].expand(10,-1).contiguous())
        scores=raw[0].softmax(-1).cpu().numpy()
        means=m[0].cpu().numpy()*core.units+np.asarray(core.trace['state_rows'][-1])
        win=int(scores.argmax())
        errors.append(float(np.max(np.abs(means[win]-np.array(pred)))))
        if ref is not None:width.append(abs(float(ref[j])-pred[6]))
        weights.append(scores);result.append(means)
    if not result:return dict(n=0)
    assert max(errors)<1e-5 and max(width+[0])<1e-5
    w=np.array(weights);m=np.array(result)
    mode=w.argmax(1)
    orig=xyz(q[ids]);later=xyz(q[ids+6])
    future=later-orig
    command=xyz(cmd[ids])-orig
    y=xyz(m.reshape(-1,7)).reshape(len(ids),-1,3)[:,:,1]-orig[:,1,None]
    best=y[np.arange(len(ids)),mode]
    weighted=xyz((m*w[:,:,None]).sum(1))[:,1]-orig[:,1]
    positive=(y>0)
    # An off-policy directional diagnostic, never used in real execution.
    # Choose the candidate direction closest to the preceding six feedback
    # samples. Count correctness separately when the next direction reverses.
    past=orig-xyz(q[ids-6])
    options=xyz(m.reshape(-1,7)).reshape(len(ids),-1,3)-orig[:,None]
    dot=(past[:,None,:]*options).sum(2)
    similarity=dot/np.maximum(1e-6,np.linalg.norm(options,axis=-1))
    previous=similarity.argmax(1)
    aligned=y[np.arange(len(ids)),previous]
    metric={}
    for key,mask,sign in [
        ('stroke',(ids>=span[0])&(ids<span[1])&(future[:,1]>4),1),
        ('start',(ids>=span[0]-6)&(ids<span[0]+9)&(future[:,1]>4)&(past[:,1]<=0),1),
        ('turn',(ids>=span[0])&(future[:,1]<-4)&(past[:,1]>0),-1),
        ('retract',(ids>=span[1])&(future[:,1]<-4),-1)]:
        metric[key]=dict(n=int(mask.sum()),modal=int((best[mask]*sign>0).sum()),
             prior=int((aligned[mask]*sign>0).sum()),past=int((past[mask,1]*sign>0).sum()),
             labels=int((command[mask,1]*sign>0).sum()),
             oracle=int((y[mask]*sign>0).any(1).sum()))
    wanted=(ids>=span[0])&(ids<span[1])
    stat={}
    for th in (0,4,8):
        keep=(future[:,1]>th)&wanted
        if not keep.any():continue
        active=(best<=0)&keep
        stat[str(th)]=dict(n=int(keep.sum()),top=int(np.sum((best>0)&keep)),
            weighted=int(np.sum((weighted>0)&keep)),any_mode=int(np.sum(positive.any(1)&keep)),
            top2=int(np.sum((np.take_along_axis(positive,w.argsort(1)[:,-2:],axis=1)).any(1)&keep)),
            command=int(np.sum((command[:,1]>0)&keep)),
            dominant=int(np.sum(((future[:,1]>np.linalg.norm(future[:,[0,2]],axis=1)))&keep)),
            strong_negative=int(np.sum((w.max(1)>.8)&active)),
            top_mm=rounded(np.median(best[keep])),motion_mm=rounded(np.median(future[keep,1])),
            active_ms=rounded(np.median((stamps[ids+6]-stamps[ids])[keep])/1e6),
            positive_mass=rounded(np.mean((w*positive).sum(1)[keep])),
            negative_mass=rounded(np.mean((w*positive).sum(1)[active]))if active.any()else None,
            closed=None if bin_goal is None else int(np.sum((bin_goal[ids]==5)&keep)))
    return dict(n=int(wanted.sum()),motion=metric,error=max(errors),width_error=max(width+[0]),stats=stat,
                all_top=int((best[wanted]>0).sum()),changes=int(np.sum(np.diff(mode)!=0)))
@torch.inference_mode()
def main():
    validate();setup();audit();cv2.setNumThreads(1)
    prof=copy.deepcopy(next(v for v in PROFILES.values()if v.get('incremental_i2') and v['epoch']==1))
    cp=INC/'epoch015.pt'
    prof.update(epoch=15,updates=6855,checkpoint=str(cp.relative_to(station.parent)),sha256=sha(cp))
    core=Readout(prof)
    z=np.load(CHAIN/'field_private.npz')
    report=read(ROOT/'interventions.json')
    refs=read(CHAIN/'comparison.json')
    paths=list(map(Path,sys.argv[2:]))
    scores={'field':[],'test':[],'seen':[],'other':[],'val':[]}
    for i,a,h in get_logs(paths):
        if i<3:continue
        folder=paths[i].with_suffix('')
        @lru_cache(maxsize=36)
        def rgb(name):
            im=cv2.imread(str(folder/name))
            return np.stack(np.hsplit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),2))
        def inputs(j):
            obs=h[j]
            return np.stack([rgb(f['images']['model'])for f in obs['window']]),dict(q=obs['q'],state_rows=obs['plan']['state_rows'],history=obs['history'])
        e=report[i]['motion']
        ids=np.arange(e['push_start']-9,min(e['push_end']+36,len(a)-6))
        q=np.array([r['q']for r in a]);cmd=np.array([r['sent']for r in a]);stamps=np.array([r['stamp']for r in a])
        r=assess(core,ids,inputs,q,cmd,stamps,z[f'base{i}'],goals(refs['chain'][i]),(e['push_start'],e['push_end']))
        assert r['n']==e['push']['n'] and r['all_top']==e['push']['along']
        scores['field'].append(r);print(i,r['n'])
    train_idx=read(INC/'train_ids.json')['I2']
    assert sha(INC/'train_ids.json')==read(INC/'pool.json')['hash']
    assert len(train_idx)==4567
    for sp in ['test','train','val']:
        d=details(sp)
        state=np.load(CACHE/'state.npy')
        action=np.load(CACHE/'command.npy')
        img=np.load(CACHE/'images.npy',mmap_mode='r')
        tm=np.load(CACHE/'stamps_ns.npy')
        gap=np.load(CACHE/'gap_after.npy')
        for i,(k,e,_) in enumerate(d['es']):
            jj=d['j'][k];start=int(e[3]);stop=int(jj[-1])+1
            y=xyz(state[start:stop].astype(float))[:,1]
            peak=int(np.argmax(y-np.minimum.accumulate(y)))
            base=int(np.argmin(y[:peak+1]))
            ids=jj[(jj>=base+start-9)&(jj<peak+start+36)&(jj+6<stop)]
            ids=ids[~gap[ids[:,None]+np.arange(6)].any(1)]
            index={j:d['idx'][x]for x,j in zip(k,jj)}
            def demo(j):
                rows=index[j]
                assert np.all(np.diff(rows)==1)
                return img[rows].transpose(0,1,3,4,2),dict(q=state[j].tolist(),state_rows=state[rows].tolist(),history=tm[rows].tolist())
            r=assess(core,ids,demo,state.astype(float),action.astype(float),tm,None,span=(base+start,peak+start))
            if sp=='train':
                flag=np.isin(k,train_idx)
                assert flag.all() if i<10 else not flag.any()
                key='seen'if flag.all()else 'other'
            else:key=sp
            scores[key].append(r);print(key,i,r['n'])
            dump('push_review.json',scores)
    validate();dump('push_review.json',scores);print('done')
if __name__=='__main__':main()
