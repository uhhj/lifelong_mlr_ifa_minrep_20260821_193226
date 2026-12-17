"""Read-only counterfactual replay from archived dual-camera inputs."""
from play import *
import time
from contextlib import redirect_stdout
from io import StringIO
key='I2-Drawer-J35-E03-M3-5-20261217'
def trials():
    return [f for f in sorted(logs.glob('20261217_*'+key+'.jsonl')) if f.name[:15] in ['20261217_150612','20261217_150738','20261217_150856']]
@torch.inference_mode()
def replay():
    fs=trials()
    net=runner.load_policy(runner.PROFILES[key])
    import copy
    packs=[calc(f) for f in fs]
    result=[]
    for k,inds in [(0,range(496,536,8)),(2,range(526,566,8))]:
        t,q,p,x,c,g,a,h=packs[k]
        dest=2-k
        x2=packs[dest][3]
        net.reset_history()
        hist=net.post.close_history
        for i in range(max(inds)+1):
            if not h[i]['plan']['recomputed']:continue
            net.rows=np.asarray(h[i]['plan']['state_rows'],np.float32)
            hist.clear()
            hist.extend((p[max(0,i-48):i,6]==5).tolist())
            start_tail=net.cube.tail
            previous=net.memory.prior.copy(),net.memory.total,net.memory.previous,net.memory.last
            raw=net._rollout(rgb(fs[k],h[i])[None],q[i].astype('f'),q[i].astype('f'))
            assert np.array_equal(raw[:,6],p[i:i+8,6])
            if i not in inds: continue
            saved=net.memory.prior.copy(),net.memory.total,net.memory.previous,net.memory.last
            orig=rgb(fs[k],h[i])
            st=np.array(h[i]['plan']['state_rows'],np.float32)
            hist.clear()
            hist.extend((p[i-48:i,6]==5).tolist())
            tail=net.cube.tail
            def forward(swap=None,change=None):
                v=orig.copy()
                if swap:
                    stream,index=swap
                    if index<2:v[:,index]=stream[:,index]
                    elif index==2:v[:,1,:,104:]=stream[:,1,:,104:]
                    else:v[:,1,:,:104]=stream[:,1,:,:104]
                net.memory.prior,net.memory.total,net.memory.previous,net.memory.last=previous
                net.cube.tail=start_tail
                net.rows=st.copy()
                now=q[i].astype('f')
                hist.clear()
                hist.extend((p[i-48:i,6]==5).tolist())
                if change=='history':hist.clear()
                elif change is not None:net.rows[:,6]=now[6]=change
                pred=net._rollout(v[None],now,now)
                net.memory.prior,net.memory.total,net.memory.previous,net.memory.last=saved
                net.cube.tail=tail
                return int((pred[:,6]==55).sum())
            nearest=480+np.linalg.norm(x2[480:565]-x[i],axis=1).argmin()
            other=rgb(fs[dest],packs[dest][-1][nearest])
            release=np.array([m['second'][-1]for m in train])
            dist=np.linalg.norm(positions(release)-x[i],axis=1)
            neighbors=[j for j in dist.argsort() if not gap[release[j]-7:release[j]].any()][:5]
            swaps=[[forward((images[release[j]-7:release[j]+1],idx))for j in neighbors]for idx in (0,1,2,3)]
            result.append(dict(trial=k+1,i=i,original=forward(),other_index=int(nearest),distance=field(np.linalg.norm(x2[nearest]-x[i])),
                other_top=forward((other,0)),other_wrist=forward((other,1)),demo_top=swaps[0],demo_wrist=swaps[1],
                demo_low=swaps[2],demo_high=swaps[3],changes=[forward(change=v) for v in [34.,55.,'history']],
                demo_distances=field(dist[neighbors]),post=round(h[i]['plan']['post_weight'],4)))
    return result
if __name__=='__main__':
    with redirect_stdout(StringIO()):
        report=replay()
    print(json.dumps(report))