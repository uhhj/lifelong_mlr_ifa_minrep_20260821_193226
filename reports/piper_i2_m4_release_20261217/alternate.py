"""Compute the approach alternative from the same M3 observations and history."""
from baseline import *
import torch,runner
@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.23)
    net=runner.load_policy(runner.PROFILES[key])
    for k in [j for j,m in enumerate(marks) if m['split']!='train']+fieldkeys:
        pack=episode(k)
        net.reset_history()
        alt=[]
        for j,(i,frames,st,q,hit,ref,t)in enumerate(series(k)):
            assert i==pack['ix'][j]
            net.rows=st
            def decode(v):
                return v[0].cpu().numpy().astype(float),v[1].cpu().numpy().copy()
            fr=decode(net.branch(net,frames[None],st))
            ba=decode(net.branch(net.post,frames[None],st))
            row=net.memory.observe(frames,q,net.params)
            assert abs(row['post']-pack['post'][j])<1e-5
            # Auxiliary comparison of contact vs free approach. Original M3
            # branch keeps its own causal history in both alternatives.
            net.cube.history=collections.deque(net.post.close_history,maxlen=48)
            tail=net.cube.tail
            rel,_,info=net.cube.infer(frames,q,st,dict(row,post=0.),fr,ba,net.mix)
            alt.append(np.c_[solve(q[:6],rel),info['score']])
            net.cube.tail=tail
            _,closed,b=net.cube.infer(frames,q,st,row,fr,ba,net.mix)
            assert np.max(abs(pack['score'][j]-b['score']))<1e-5
            net.post.close_history.extend(closed[hit].tolist())
        np.save(here/f'front{k}.npy',np.array(alt))
        print('finished',k,flush=True)
if __name__=='__main__':run()
