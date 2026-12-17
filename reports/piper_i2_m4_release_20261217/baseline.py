"""Archive inference with the installed M3. No device interface is created."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,sys.argv[2])
from inputs import *
here=Path(__file__).resolve().parent
key='I2-Drawer-J35-E03-M3-5-20261217'
def dump(name,data): (here/name).write_text(json.dumps(data,allow_nan=False,indent=1)+'\n')
def series(k):
    if isinstance(k,str):
        f=next(logs.glob('20261217_'+k+'_*'+key+'.jsonl'))
        t,q,p,x,c,g,a,h=calc(f)
        for j,u in enumerate(h):
            if not u['plan']['recomputed']:continue
            hit=[]
            for l in range(j,min(len(t),j+8)):
                if l>j and h[l]['plan']['recomputed']:break
                hit.append(h[l]['plan']['offset'])
            yield j,rgb(f,u),np.array(u['plan']['state_rows'],np.float32),q[j].astype('f'),hit,p[j:j+len(hit)],t[j]
    else:
        last=-10
        for i in windows(marks[k]):
            if i<last+8:continue
            yield int(i),images[i-7:i+1].copy(),state[i-7:i+1].copy(),state[i].copy(),list(range(8)),None,float(i-marks[k]['start'])/30
            last=i
def episode(k):return dict(np.load(here/f'base{k}.npz'))
fieldkeys=['150612','150738','150856']
if __name__=='__main__':
    import torch,runner
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.23)
    report={}
    net=runner.load_policy(runner.PROFILES[key])
    assert net.__class__.__name__=='M3Predictor'
    for k in [j for j,m in enumerate(marks) if m['split']!='train']+fieldkeys:
        net.reset_history()
        records=[]
        err=[]
        for i,frames,st,q,hit,ref,t in series(k):
            net.rows=st
            pred=net._rollout(frames[None],q,q)
            if ref is not None:err.append(np.max(abs(pred[hit]-ref)))
            score=np.array(net.info['close_score'])
            assert np.array_equal(pred[:,6],np.where(score>.5,5,55))
            net.post.close_history.extend((pred[hit,6]==5).tolist())
            records.append(dict(ix=i,st=st,t=t,screen=frames[-1,1],q=q,
                used=np.isin(np.arange(8),hit),pred=pred,score=score,post=net.info['post_weight'],
                phase=net.info['cube_phase']))
        data={n:np.array([v[n]for v in records]) for n in records[0]}
        if err:assert max(err)<1.e-5
        else:
            suffix='m3' if marks[k]['split']=='val' else 'candidate'
            before=dict(np.load(Path(sys.argv[2])/f'{k}_{suffix}.npz'))
            assert np.array_equal(before['ix'],data['ix']) and np.array_equal(before['closed'],data['pred'][:,:,6]==5)
        np.savez(here/f'base{k}.npz',**data)
        report[str(k)]=dict(blocks=len(records),steps=int(data['used'].sum()),max_error=float(max(err)) if err else None)
        print(k,report[str(k)],flush=True)
    dump('base.json',report)
