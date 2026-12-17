"""Read-only prediction on saved observations, without a device backend."""
from common import *
import torch
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.20)
import runner

class Engine:
    def __init__(self):
        self.obj=runner.load_policy(runner.PROFILES[profile])
        assert list(self.obj.targets)==[55.,5.,5.,55.]
        self.reset()

    def reset(self):
        self.obj._discard_plan()
        self.post=False

    @torch.inference_mode()
    def eval(self,stack,st,back):
        o=self.obj.post if back else self.obj
        o.rows=np.asarray(st,'f')
        o._rollout(stack[None],st[-1],st[-1])
        rel=o.static_outputs[0].cpu().numpy().copy().astype(float)
        prob=o.static_outputs[1].softmax(-1).cpu().numpy().copy()
        return rel,prob

    def consume(self,jaw):
        self.obj.post.close_history.extend(np.isin(jaw,[1,2]).tolist())
        self.post=self.post or bool(np.isin(jaw,[1,2]).any())

    def old(self,stack,st):
        rel,prob=self.eval(stack,st,self.post)
        changed=rel.copy()
        if not self.post:
            from wrist_approach.visual import shift
            changed[:,:3]+=shift(stack[:,1],self.obj.fit)
        return changed,prob.argmax(1),rel

def stream(key):
    if key.startswith('field'):
        f=files[int(key[-1])]
        ids,t,q,p,a,h=fields(f)
        for i,b in zip(ids,np.r_[ids[1:],len(q)]):
            plan=h[i]['plan']
            st=np.array(plan['state_rows'])
            assert np.allclose(st[-1],q[i],atol=1e-5)
            yield i,np.array([z['plan']['offset'] for z in h[i:b]]),rgb(f,h[i]),st,plan
    else:
        m=marks[int(key)]
        last=-100
        for i in windows(m):
            if i<last+8:continue
            yield int(i),np.arange(8),images[i-7:i+1],state[i-7:i+1].astype(float),None
            last=i

def keys(mode):
    if mode=='field':return ['field0','field1']
    return [str(k) for k,m in enumerate(marks)if m['split']==mode]
def old_run(engine,key):
    engine.reset()
    rows=[]
    for i,n,stack,st,plan in stream(key):
        back=engine.post
        rel,jaw,raw=engine.old(stack,st)
        if plan:
            assert back==(plan['policy_stage']=='post')
            assert ['OPEN CLOSE HOLD RELEASE'.split()[j] for j in jaw]==plan['jaw_plan'],(i,jaw,plan['jaw_plan'])
        rows.append([i,len(n),back,rel,jaw,raw])
        engine.consume(jaw[n])
    ix,num,post,pose,jaw,raw=map(np.asarray,zip(*rows))
    if key.startswith('field'):
        ids,t,q,p,a,h=fields(files[int(key[-1])])
        replay=np.vstack([solve(q[j,:6],pred)[[v['plan']['offset'] for v in h[j:j+k]]]for j,k,pred in zip(ix,num,pose)])
        assert np.array_equal(np.concatenate([z[[v['plan']['offset'] for v in h[j:j+k]]] for j,z,k in zip(ix,jaw,num)]),np.array(['OPEN CLOSE HOLD RELEASE'.split().index(v['plan']['jaw_intent'])for v in h]))
        print('max prediction error rad',np.max(abs(replay-p[:,:6])))
    np.savez(root/f'old_{key}.npz',ix=ix,n=num,back=post,rel=pose,jaw=jaw,raw=raw)
    print('replayed',key,len(ix),num.sum())
if __name__=='__main__':
    engine=Engine()
    for mode in ['field','val','test']:
        for key in keys(mode):
            old_run(engine,key)
    print('done')
