"""Logged replans only. Restore the causal state before each view intervention."""
from records import *
import torch,runner,i2_aligned_a0 as mod
torch.set_num_threads(2)
net=runner.load_policy(runner.PROFILES[profile])
@torch.inference_mode()
def branches(stack,q,rows):
    front=net.branch(net,stack[None],rows)
    back=net.branch(net.post,stack[None],rows)
    def decode(out):
        return out[0].cpu().numpy().astype(float),out[1].cpu().numpy()
    z=net.memory.observe(stack,q,net.params)
    fr,ba=decode(front),decode(back)
    pose,jaw=mod.fuse(z,fr,ba)
    origin,rot=fk(q[:6].astype(float))
    def point(delta):
        return field(origin+rot@delta[-1,:3])
    return pose,jaw,z,[point(fr[0]),point(ba[0]),point(z['delta']),point(pose)]
def recall():
    return net.memory.prior.copy(),net.memory.total,net.memory.previous,net.memory.last
def restore(x):
    net.memory.prior,net.memory.total,net.memory.previous,net.memory.last=x
checks=[]
for k in [1,2,3]:
    f=files[k]
    t,q,p,x,c,g,a,h=calc(f)
    net.reset_history()
    events=[]
    paired=[]
    if k!=2:
        other=files[4-k]
        _,_,_,ox,_,_,_,oh=calc(other)
    for j,u in enumerate(h):
        plan=u['plan']
        if plan['recomputed']:
            stack=rgb(f,u)
            st=np.asarray(plan['state_rows'],np.float32)
            current=q[j].astype(np.float32)
            before=recall()
            pose,jaw,z,points=branches(stack,current,st)
            after=recall()
            assert [mod.INTENTS[v]for v in jaw]==plan['jaw_plan']
            if 200<=j<=248:
                def count(values):
                    return int(np.isin(values,[1,2]).sum())
                tmp=list(net.post.close_history)
                restore(before)
                q55=current.copy()
                q55[-1]=55.
                s55=st.copy()
                s55[-1,-1]=55.
                width=count(branches(stack,q55,s55)[1])
                net.post.close_history.clear()
                restore(before)
                prior=count(branches(stack,current,st)[1])
                net.post.close_history.extend(tmp)
                events.append([j,round(float(q[j,-1]),2),count(jaw),width,prior])
                restore(after)
            if k!=2 and 328<=j<=376:
                ix=np.arange(320,385)
                alt=int(ix[np.argmin(abs(ox[ix,2]-x[j,2]))])
                rgb2=rgb(other,oh[alt])
                swaps=[]
                for cam in (0,1):
                    restore(before)
                    mix=stack.copy()
                    mix[:,cam]=rgb2[:,cam]
                    swaps.append(branches(mix,current,st)[3][-1])
                restore(after)
                paired.append([j,alt,field(x[j,2]-ox[alt,2]),points[-1],swaps])
        net.post.close_history.append(plan['jaw_intent'] in ('CLOSE','HOLD'))
    checks.append(dict(release=events,same_height=paired))
times=cache('stamps_ns')
timings=stat([(int(times[m['stop']-1])-int(times[m['second'][0]]))/1e9 for m in train])
(root/'sensitivity.json').write_text(json.dumps(dict(trials=checks,seconds_after_second=timings)))
print('verified')
