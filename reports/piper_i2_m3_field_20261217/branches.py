"""Read-only counterfactual replay from archived dual-camera inputs."""
from play import *
import time
from contextlib import redirect_stdout
from io import StringIO
key='I2-Drawer-J35-E03-M3-5-20261217'
def trials():
    return [f for f in sorted(logs.glob('20261217_*'+key+'.jsonl')) if f.name[:15] in ['20261217_150612','20261217_150738','20261217_150856']]
@torch.inference_mode()
def probe():
    net=runner.load_policy(runner.PROFILES[key])
    result=[]
    fs=trials()
    packs=[calc(f) for f in fs]
    for k,(t,q,p,x,c,g,a,h) in enumerate(packs):
        net.reset_history()
        check=[]
        summary=[]
        for i,r in enumerate(h):
            if not r['plan']['recomputed']:continue
            rgb8=rgb(fs[k],r)
            st=np.array(r['plan']['state_rows'],np.float32)
            feedback=q[i].astype('f')
            net.rows=st
            past=np.array(p[max(0,i-48):i,6]==5)
            def run_branch(ob,history,frames,states):
                ob.close_history.clear()
                ob.close_history.extend(history.tolist())
                arm,cls=decode(net.branch(ob,frames[None],states))
                return arm.copy(),cls.copy()
            net.post.close_history.clear()
            net.post.close_history.extend(past.tolist())
            raw=net._rollout(rgb8[None],feedback,feedback)
            for j in range(i,min(i+8,len(t))):
                if j>i and h[j]['plan']['recomputed']:break
                check.append(np.max(abs(raw[h[j]['plan']['offset']]-p[j])))
            if (k!=1 and 480<=i<=608) or (k==1 and i<=128):
                def alt(width=None,clear=False,swap=None,branch=net.post):
                    obs=st.copy()
                    if width is not None:obs[:,6]=width
                    frame=rgb8.copy()
                    if swap is not None:
                        other=2 if k==0 else 0
                        frame[:,swap]=rgb(fs[other],packs[other][-1][i])[:,swap]
                    b,pr=run_branch(branch,past*0 if clear else past,frame,obs)
                    cl=pr[:,1:3].sum(1)
                    return [int((cl>.5).sum()),round(float(cl.mean()),3),field(fk(feedback[:6])[1]@b[-1,:3])]
                if k==1:
                    summary.append([i,alt(branch=net),alt(width=55,branch=net),alt(swap=1,branch=net),alt(swap=0,branch=net)])
                else:
                    block=[i,alt(),alt(width=34),alt(width=55),alt(clear=True),alt(swap=1),alt(swap=0)]
                    summary.append([u[:2]if isinstance(u,list)else u for u in block])
        assert len(check)==len(t) and max(check)<.0001,(k,len(check),max(check))
        result.append(dict(steps=len(check),max_error=float(max(check)),data=summary))
    return result
if __name__=='__main__':
    with redirect_stdout(StringIO()):
        report=probe()
    print(json.dumps(report))