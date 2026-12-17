import sys,json,hashlib,time
from pathlib import Path
sys.path.insert(0,sys.argv[2])
from inputs import *
K=key.replace('M4','M5')
F=[f for f in sorted(logs.glob("20261217_*"+K+".jsonl")) if f.name[9:15] in ['164518','164728','164859','165020']]
D=Path.cwd()
def dump6(name,v):
 (D/name).write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1))

import torch,runner,hashlib
from catalog import WORK
from i1_native_can import bounded_i1_target
from pathlib import Path
def fingerprint(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def check():
    p=runner.PROFILES[K]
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
    weights['bank']=fingerprint(WORK/p['field_m5']['bank'])
    assert weights['bank']==p['field_m5']['sha256']==fingerprint(Path(sys.argv[2])/'bank.npz')
    return dict(weights=weights,sources={f.name:fingerprint(f) for f in sorted(s.glob('*.py'))+[s/'profiles.json']})

from i2_m5 import Correction
def repair(rows):
    # Only an isolated nonphysical dip within the available window.
    a=rows.copy()
    for i in range(1,len(a)):
        u=rows[i,6]
        if u<0 or (u==0 and rows[i-1,6]>20 and i+1<len(rows) and rows[i+1,6]>20):
            a[i,6]=np.mean([rows[j,6] for j in [i-1,i+1] if j<len(rows) and rows[j,6]>0] or [a[i-1,6]])
    return a
@torch.inference_mode()
def main():
    torch.cuda.set_per_process_memory_fraction(.18)
    torch.set_num_threads(2)
    proof=check()
    assert dict(rd(Path(sys.argv[2])/'baseline.json')['weights'],bank=proof['weights']['bank'])==proof['weights']
    net=runner.load_policy(runner.PROFILES[key])
    bank=dict(np.load(Path(sys.argv[2])/'bank.npz'))
    proof['runs']=[]
    for k,f in enumerate(F,1):
        t,q,p,x,c,g,a,h=calc(f)
        st=get(f)[1]
        ids=[i for i,v in enumerate(h)if v['plan']['recomputed']]
        for cleaned in [False,True]:
            net.reset_history()
            ctl=None
            records=[];err=[];mod=[]
            for i,end in zip(ids,ids[1:]+[len(q)]):
                v=h[i]['plan']
                frames=rgb(f,h[i])
                reset=v['solve_reason']=='window_changed'
                if reset:net._discard_plan();ctl=None
                assert len(net.post.close_history)==v['prior_steps']
                raw=np.array(v['state_rows'],np.float32)
                clean=repair(raw)
                if not np.array_equal(raw,clean):mod.append(int(i))
                net.rows=clean if cleaned else raw
                obs=q[i].astype('f')
                if cleaned and obs[6]<0:obs[6]=clean[-1,6]
                old=net._rollout(frames[None],obs,obs)
                if ctl is None:ctl=Correction(bank,obs.astype(float),frames)
                kind=net.info['handle_scores'];phase=net.info['phase_weights']
                adj=ctl.plan(obs.astype(float),old,frames[-1,1],kind,phase)
                inds=[w['plan']['offset'] for w in h[i:end]]
                for j in inds:
                    net.post.close_history.append(bool(net.original[j]))
                    ctl.acknowledge(adj[j,6])
                err.append(float(abs(adj[inds]-p[i:end]).max()))
                records.append((old.copy(),kind,phase,frames[-1,1],reset))
            if not cleaned:
                baseerr=max(err)
                nominal,kk,ph,_,_=map(np.array,zip(*records))
                if mod:continue
            clean,kind,phase,wrist,reset=map(np.array,zip(*records))
            np.savez(f'run{k}.npz',t=t,q=q,p=p,c=c,g=g,starts=ids,nominal=nominal,kk=kk,ph=ph,clean=clean,kind=kind,phase=phase,wrist=wrist,reset=reset,
                     offsets=[w['plan']['offset']for w in h],orig=[w['sent']for w in a],measured=[w['measured_at_send']for w in a],prev=st['initial'],
                     dt=np.diff([st['mono_ns']]+[w['mono_ns']for w in a])*1.e-9)
            rec=dict(n=len(t),queries=len(ids),changed=mod,run=f.name[9:15],error=baseerr,hash=fingerprint(f))
            proof['runs'].append(rec)
            print(rec,flush=True)
            break
    assert check()==dict(weights=proof['weights'],sources=proof['sources'])
    dump6('frozen.json',proof)
if __name__=='__main__':main()
