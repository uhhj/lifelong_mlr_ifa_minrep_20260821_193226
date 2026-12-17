"""Recompute original M4 stream and cache only offline replay inputs locally."""
from inputs import *
import torch,runner,hashlib
from catalog import WORK
from i1_native_can import bounded_i1_target
from pathlib import Path
def fingerprint(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check():
    p=runner.PROFILES[key]
    assert (p['duration'],p['gripper_close_mm'],p['gripper_open_mm'],p['gripper_transport'])==(23,5,55,'pika_usb17')
    weights={}
    for item in [p['staged']['front'],p['staged']['post'],p]:
        assert fingerprint(WORK/item['checkpoint'])==item['sha256']
        weights[Path(item['checkpoint']).parent.parent.name+'/'+Path(item['checkpoint']).name]=item['sha256']
    for k in ['aligned_a0','cube_m3','release_m4']:
        obj=p[k]
        for file,digest in (obj['sha256'].items() if isinstance(obj['sha256'],dict) else [('',obj['sha256'])]):
            assert fingerprint(WORK/obj['path']/file)==digest
            weights[k+'/'+file]=digest
    assert fingerprint(WORK/p['wrist_file'])==p['wrist_sha256']
    weights['wrist']=p['wrist_sha256']
    return dict(weights=weights,sources={f.name:fingerprint(f) for f in sorted(s.glob('*.py'))+[s/'profiles.json']})
@torch.inference_mode()
def replay():
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(2)
    before=check()
    net=runner.load_policy(runner.PROFILES[key])
    rows=[]
    for k,f in enumerate(files,1):
        t,q,p,x,c,g,a,h=calc(f)
        start=get(f)[1]
        net.reset_history()
        images0=[]; blocks=[]; errors=[]
        ids=[i for i,v in enumerate(h) if v['plan']['recomputed']]
        for i,end in zip(ids,ids[1:]+[len(q)]):
            assert h[i]['plan']['recomputed']
            frames=rgb(f,h[i])
            net.rows=np.array(h[i]['plan']['state_rows'],np.float32)
            inp=q[i].astype('f')
            y=net._rollout(frames[None],inp,inp)
            images0.append(frames[-1,1])
            n=end-i
            hit=[v['plan']['offset'] for v in h[i:end]]
            y=y[hit]
            errors.append(float(np.max(abs(y[:n]-p[i:i+n]))))
            blocks.append(y)
            for j in hit:net.post.close_history.append(bool(net.original[j]))
        assert max(errors)<1e-5,(k,max(errors))
        prev=start['initial']
        measured=np.array([b['measured_at_send'] for b in a])
        sent=np.array([b['sent'] for b in a])
        dt=np.diff([start['mono_ns']]+[b['mono_ns'] for b in a])*1e-9
        original=[]
        for b,measure,delta in zip(p,measured,dt):
            prev=bounded_i1_target(b,measure,prev,delta,b3_tracking=True,arm_only=True)+[b[6]]
            original.append(prev)
        err=float(np.max(abs(sent-original)))
        assert err<1e-6,err
        plans=[r['plan'] for r in [h[i] for i in ids]]
        stamps=np.array([b['gripper_at_image']['stamp_ns'] for b in a])
        np.savez(root/f'run{k}.npz',t=t,q=q,p=np.vstack(blocks)[:len(q)],x=x,dt=dt,current=c,
                 sent=sent,prev=start['initial'],measured=measured,writes=g,stamp=stamps,
                 starts=ids,wrist=images0,first=rgb(f,h[0])[:,1],kind=[v['handle_scores'] for v in plans],
                 phase=[v['phase_weights'] for v in plans],status=[b['gripper_at_image']['status'] for b in a])
        rows.append(dict(sha256=fingerprint(f),n=len(t),blocks=len(plans),max_rad=max(errors),max_sent=err,
                         writes=g.tolist(),jaw_diff=int(np.sum(np.vstack(blocks)[:len(q),6]!=p[:,6]))))
        print(k,rows[-1],flush=True)
    assert check()==before
    dump('baseline.json',dict(runs=rows,**before))
if __name__=='__main__':replay()
