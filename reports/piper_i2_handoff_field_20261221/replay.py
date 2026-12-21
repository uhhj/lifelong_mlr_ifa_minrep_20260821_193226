"""Compare installed and parent models. Uses archived RGB and state only, with no session, actuator, or camera."""
import sys,io,contextlib,zlib,base64,json,hashlib,functools,gc
from pathlib import Path
import numpy as np
from contextlib import redirect_stdout
station,parent,logs=sys.argv[1:]
sys.argv=['read_only',station,'installed']
with redirect_stdout(io.StringIO()):
    import validate as v
    from validate import runner,torch,cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(.40)
    result=[]
    @functools.lru_cache(maxsize=32)
    def load(p):
        return v.image(p)
    @torch.inference_mode()
    def replay(model,path):
        d=path.with_suffix('')
        sent=[r for b in path.open('rb') if b'"sent"' in b and (r:=json.loads(b)).get('sent')]
        db={u['stamp']:u for b in (d/'inputs.jsonl').open('rb') if b'"execute"'in b and (u:=json.loads(b)).get('mode_at_query')=='execute'}
        model.reset_history()
        rows=[];h=hashlib.sha256(); gaps=0
        for r in sent:
            u=db[r['stamp']]
            w=u['window']
            seq=[tuple(x['cameras'][role]['sequence'] for role in ('external','wrist')) for x in w]
            assert len(seq)==8
            gaps+=int(not (np.diff(seq,axis=0)==1).all())
            x=np.stack([load(d/b['images']['model'])for b in w])
            q=dict(q=u['q'],state_rows=u['plan']['state_rows'],execution=1,mode_at_query='execute')
            h.update(x.tobytes())
            y=model.predict_window(x,q,u['history'],seq)
            tr=model.trace
            assert tr['ready'] and np.isfinite(y).all()
            rows.append(dict(p=np.asarray(y,float).tolist(),owner=tr['arm_model'],jaw=tr['jaw_logits'],phase=int(tr['m6_stage']),mode=tr.get('handoff_mode','prior'),stamp=r['stamp']))
        return dict(rows=rows,inputs=h.hexdigest(),gaps=gaps)
    for name in [v.ID,parent]:
        model=runner.load_policy(runner.PROFILES[name])
        result.append([replay(model,next(Path(logs).glob(k+'_*I2-*.jsonl')))for k in ('20261221_163302','20261221_164946')])
        del model
        gc.collect();torch.cuda.empty_cache()
print(base64.b64encode(zlib.compress(json.dumps(result,separators=(',',':')).encode(),5)).decode())
