"""Cache the unchanged reference model and the three chronological offline input streams. No actuation."""
from stage5 import *
from functools import lru_cache
from handoff_predictor import Handoff
keys=['20261221_163302','20261221_164946','20261217_205040']
HASH=["02d18bcd52c38b2309bda9e84476eb688c754d5aafe2401261ff5fa253cff709","ec19d9b6cb9498fc3828f9c52b74571d7dda8a31dc80392c3674bc63e158d39c","2ad79024a0e189dcd604eb7c84004b834d960a9f37aa7403551f533c2de1b9d3"]
INP=["2d7490ffa767dd9ae78f746029dd67a2c34a1b0555cab0fcfb9918572495ebcf","0b43b04066221ba34659df85561cdc63bfa85585a36a5fdff04ef63bd3f4d048","c20cf143ba1eb5b81df1cf27253649ddb4e46874a2bc35de372144be9dcffd89"]
@lru_cache(28)
def pixel(path):
    im=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
    assert im.shape==(144,384,3)
    return np.stack(np.hsplit(im,2))
def scanlog(i):
    p,=LOGS.glob(keys[i]+'_*I2-*.jsonl')
    d=p.with_suffix('')
    src=d/'inputs.jsonl'
    assert sha(p)==HASH[i] and sha(src)==INP[i]
    y=[json.loads(b) for b in p.open('rb') if b.strip()]
    assert i==2 or y[0]['task']==ID
    init=next(q for q in y if q['event']=='start')
    rec=[m for m in y if m.get('sent')]
    assert len(rec)==[714,810,704][i]
    rows={u['stamp']:u for b in src.open('rb')if b'"execute"'in b and (u:=json.loads(b)).get('mode_at_query')=='execute'}
    for q in rec:
        u=rows[q['stamp']]
        image=np.stack([pixel(d/b['images']['model'])for b in u['window']])
        seq=[tuple(b['cameras'][k]['sequence']for k in ('external','wrist'))for b in u['window']]
        assert len(seq)==8 and (np.diff(seq,axis=0)==1).all()
        args=(image,dict(q=u['q'],state_rows=u['plan']['state_rows'],execution=1,mode_at_query='execute'),u['history'],seq)
        yield init,args,q,u

def events(w,t):
    return [[int(j),round(float(t[j]),4),int(w[j])]for j in [0,*np.flatnonzero(np.diff(w)!=0)+1]]
@torch.inference_mode()
def snapshot(model,i):
    model.reset_history()
    outv=[];chk=hashlib.sha256();lat=[]
    for j,(z,args,m,u) in enumerate(scanlog(i)):
        chk.update(args[0].tobytes())
        t0=time.perf_counter_ns()
        b=model.predict_window(*args)
        lat.append((time.perf_counter_ns()-t0)*1.e-6)
        tr=model.trace
        assert tr['ready'] and not tr['missing_state_indices']
        x=model.first._input()[0][0].detach().clone().cpu().numpy()
        if i<2:
            assert np.max(abs(np.array(m['p'])-b))<2.e-6 and m['sent'][6]==b[-1],j
        a=np.asarray(m['q']);p=np.asarray(b)
        d=dict(q=a,p=p,live=m['p'],sent=m['sent'],meas=m['measured_at_send'],
            phase=int(tr['m6_stage']),jaw=tr['jaw_logits'],jointview=tr['pick4_active'],blend=tr.get('pick4_blend',0.),
            t=(m['mono_ns']-z['mono_ns'])*1e-9,cam=(m['stamp']-z['mono_ns'])*1e-9,stamp=m['stamp'],
            core_goal=tr['pick4_parent_goal'],core_stage=tr['pick4_parent_stage'],arm=tr['arm_model'],
            grip_ma=m['gripper_at_image']['current_ma'],scene=args[0][-1],x=x,core=tr.get('pick4_parent_target',b[:6]))
        outv.append(d)
        if j==0:first=z['initial']
        if j%400==0:emit('cached',i,j,x.shape)
    obj={k:np.array([q[k]for q in outv]) for k in outv[0]}
    obj['initial']=np.array(first)
    assert np.max(abs(obj['x'][:,-7:-1]-obj['q'][:,:6]))<.00005
    assert np.max(abs(obj['x'][:,-1]*1000-obj['q'][:,6]))<.005
    if i<2:assert chk.hexdigest()==["db476e4949f64a20e10ce0e7103a54bd864ef8ba9d84ae38ff23ab7c887dc5c7","1babd7a3218629f5c7a432caa503b5775854da9e6ed712a7fd8a0a6ab4e9c241"][i]
    src=D/f'archive{i}.npz'
    np.savez(src,**obj)
    result=dict(i=i,n=len(outv),raw=HASH[i],inputs=INP[i],pixels=chk.hexdigest(),private=sha(src),ms=np.percentile(lat,[50,95,100]),
       observed=events(obj['sent'][:,6],obj['t']),parent=events(obj['p'][:,6],obj['t']),
       reference_error=float(abs(obj['live']-obj['p']).max())if i<2 else None)
    out('record'+str(i),result)
    emit('record',i,result['n'],result['parent'],result['reference_error'])
def cached(i):
    f=D/f'archive{i}.npz';assert sha(f)==get('record'+str(i))['private']
    return dict(np.load(f,allow_pickle=False))
if __name__=='__main__':
    init();state()
    assert get('audit')['artifacts']==hashes()
    model=Handoff(cfg)
    for i in ([int(q)for q in sys.argv[1:]]or range(3)):snapshot(model,i)
    emit('PASS',torch.cuda.max_memory_reserved()/2**30)
