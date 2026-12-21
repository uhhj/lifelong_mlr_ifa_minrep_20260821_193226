"""Fixed-input diagnostic. Predictor only, no hardware handles or recording writes.
One bad width is substituted consistently across the overlapping eight-frame windows.
The held value is a counterfactual, never a live input. The optional interpolation was not used.
"""
from pathlib import Path
import sys,os,io,json,hashlib,base64,zlib,functools
from contextlib import redirect_stdout
import numpy as np
s=Path(sys.argv[1]); work=Path(sys.argv[2]);logs=Path(sys.argv[3]);cases=json.loads(sys.argv[4])
sys.path.insert(0,str(work))
sys.argv=['audit',str(s),'installed']
KEYS=["20261221_192801","20261221_193320","20261221_193412","20261221_193533","20261221_193634","20261221_193733","20261221_193858","20261221_193947","20261221_194057","20261221_194226","20261221_194449","20261221_194550"]
with redirect_stdout(io.StringIO()):
    import validate as v
    from validate import runner,torch,cv2
    cv2.setNumThreads(1);torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.22)
    assert v.digest(s/v.MODULE)==v.digest(work/v.MODULE)
    assert v.cfg['quiet']['sha256']==v.QUIET==v.digest(v.WORK/v.cfg['quiet']['path'])
    @functools.lru_cache(32)
    def image(p):
        raw=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
        assert raw.shape==(144,384,3)
        return np.stack(np.hsplit(raw,2))
    model=runner.load_policy(v.cfg)
    f=model.place.step
    parents=[]
    def watch(raw,*args):
        parents.append(list(raw))
        return f(raw,*args)
    model.place.step=watch
    @torch.inference_mode()
    def replay(i,branch):
        p,=logs.glob(KEYS[i-1]+'_*I2-*.jsonl')
        d=p.with_suffix('')
        rec=[r for b in p.open('rb')if b'"sent"'in b and (r:=json.loads(b)).get('sent')]
        db={r['stamp']:r for b in (d/'inputs.jsonl').open('rb')if b'"execute"'in b and (r:=json.loads(b)).get('mode_at_query')=='execute'}
        model.reset_history();parents.clear()
        pixels=hashlib.sha256()
        if i==1:
            key=rec[625]['stamp']
            motor=json.loads((d/'pika_motor_history.json').read_bytes())['rows']
            ns=rec[625]['gripper_at_image']['stamp_ns']
            left=max((a[0],a[1])for a in motor if a[0]<ns and a[1]>0)
            right=min((a[0],a[1])for a in motor if a[0]>ns and a[1]>0)
            if branch=='hold':sub=left[1]
            if branch=='interp':sub=left[1]+(right[1]-left[1])*(ns-left[0])/(right[0]-left[0])
        out=[];bad=[];prediction=[];prob=[];modes=[]
        for j,r in enumerate(rec):
            u=db[r['stamp']]
            w=u['window']
            seq=[tuple(x['cameras'][role]['sequence']for role in ('external','wrist'))for x in w]
            assert len(seq)==8 and (np.diff(seq,axis=0)==1).all()
            x=np.stack([image(d/b['images']['model'])for b in w])
            q=dict(q=u['q'],state_rows=u['plan']['state_rows'],execution=1,mode_at_query='execute')
            if i==1 and key in u['history']:
                k=u['history'].index(key)
                assert q['state_rows'][k][6]<-17
                bad.append([j,k])
                if branch!='raw':
                    q['state_rows'][k][6]=sub
                    if k==7:q['q'][6]=sub
            pixels.update(x.tobytes())
            y=model.predict_window(x,q,u['history'],seq)
            tr=model.trace
            assert tr['ready']and np.isfinite(y).all()
            out.append(y);prediction.append(r['p']);modes.append(tr['arm_model'])
            if i==1 and 620<=j<=647:prob.append([j,tr['quiet_prob']])
        a=np.asarray(out);expected=np.asarray(prediction)
        assert len(parents)==len(rec)
        n=625 if branch!='raw' else len(a)
        err=float(np.max(abs(a[:n]-expected[:n])))
        assert err<.000002 and np.array_equal(a[:n,6],expected[:n,6]),(i,branch,err)
        return dict(n=len(a),same_prefix=n,max_diff=err,changes=[[j,int(z[6])]for j,z in enumerate(out) if j==0 or z[6]!=out[j-1][6]],
            replace=bad,policy=i,branch=branch,sub=float(sub)if branch!='raw'else None,probs=prob,
            sha=v.digest(p),pixels=pixels.hexdigest(),parent=list(parents),out=out,mode=modes)
    result=[replay(*c)for c in cases]
print(base64.b64encode(zlib.compress(json.dumps(result,separators=(',',':')).encode(),4)).decode())
