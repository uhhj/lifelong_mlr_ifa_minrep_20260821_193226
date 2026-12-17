"""Counterfactual test. Images and six joints are never changed for the width test."""
from play import *
from score import pred
@torch.inference_mode()
def counter(net,key,change=False):
    net.reset_history()
    candidate=Candidate()
    params=rd(root/'selected.json')['params']
    test=not key.startswith('r')
    if test:
        m=marks[int(key)]
        stable=m['second'][1]
    else:
        other=6-int(key[1:])
        dest=np.load(root/f'field{other}.npz')['uv']
    actual=pred(key,'candidate')
    for h,(i,stack,q,st,n) in enumerate(stream(key)):
        if not test and i>376:break
        trial=test and stable+7<=i<min(stable+26,m['second'][-1])
        if test and i>=stable+26:break
        past=tuple(candidate.history)
        row=net.memory.observe(stack,q,net.params)
        def branch(state8):
            net.post.close_history.clear()
            net.post.close_history.extend(past)
            return (decode(net.branch(net,stack[None],state8)),decode(net.branch(net.post,stack[None],state8)))
        fr,ba=branch(st)
        if not test and change:candidate.uv=dest
        oldtail=candidate.tail
        rel,closed,info=candidate.infer(stack,q,st,row,fr,ba,params)
        if not change:
            assert np.array_equal(closed,actual['closed'][h])
            assert np.max(abs(rel-actual['rel'][h]))<1e-5
        if trial:
            # Single-window sensitivity to empty-like feedback, fixed A0 context.
            feedback=st.copy()
            feedback[:,6]=5.
            q2=q.copy()
            q2[6]=5.
            candidate.tail=oldtail
            f,b=branch(feedback)
            r2,c2,v2=candidate.infer(stack,q2,feedback,row,f,b,params)
            def rowstats(c,v,r):
                return [int(c.sum()),round(float(v['stage'][8]),4),round(float((fk(q[:6])[1]@r[-1,:3])[2]),2)]
            return dict(key=key,after=int(i-stable),original=rowstats(closed,info,rel),
                        intervention=rowstats(c2,v2,r2))
        if not test and i>=328:
            rot=fk(q[:6])[1]
            results.append((rot@(rel[-1,:3]-actual['rel'][h,-1,:3]))[:2])
        candidate.history.extend(closed[:n].tolist())
    if not test:return dict(key=key,mean=field(np.mean(results,0)),dist=field(np.linalg.norm(results,axis=1).mean()),n=len(results))

if __name__=='__main__':
    net=runner.load_policy(runner.PROFILES[profile])
    trials=[counter(net,k)for k in keys('test')]
    swaps=[]
    for k in ['r2','r4']:
        results=[]
        swaps.append(counter(net,k,True))
    save('intervene.json',dict(width=trials,swap_start=swaps))
    print('intervention done',flush=True)
