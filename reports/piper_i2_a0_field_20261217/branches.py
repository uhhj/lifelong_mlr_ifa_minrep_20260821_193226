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
out=[]
for k,f in enumerate(files):
    t,q,p,x,c,g,a,h=calc(f)
    net.reset_history()
    peak=[]
    samples=[]
    for j,u in enumerate(h):
        plan=u['plan']
        if plan['recomputed']:
            stack=rgb(f,u)
            st=np.asarray(plan['state_rows'],np.float32)
            current=q[j].astype(np.float32)
            before=recall()
            pose,jaw,z,points=branches(stack,current,st)
            assert [mod.INTENTS[v]for v in jaw]==plan['jaw_plan']
            ref=solve(current[:6],pose)
            trial=[]
            if k in (1,3) and 328<=j<=376:
                after=recall()
                other=files[4-k]
                if j==328:alt=get(other)[3]
                second=rgb(other,alt[j])
                for cam in (0,1):
                    restore(before)
                    mix=stack.copy()
                    mix[:,cam]=second[:,cam]
                    trial.append(branches(mix,current,st)[3][-1])
                restore(after)
            if (k==0 and 104<=j<=192) or (k!=0 and (112<=j<=144 or 200<=j<=248 or j>=320)):
                samples.append([j,points,trial,int(np.isin(jaw,[1,2]).sum())])
        peak.append(float(abs(ref[plan['offset']]-p[j,:6]).max()))
        net.post.close_history.append(plan['jaw_intent'] in ('CLOSE','HOLD'))
    out.append(dict(steps=len(q),err=max(peak),rows=samples))
    print('pass',k,max(peak),flush=True)
(root/'branches.json').write_text(json.dumps(out))
