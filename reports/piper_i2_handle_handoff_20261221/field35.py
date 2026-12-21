"""Paired chronological replay of both complete policies. No real-time hardware imports."""
from offline_adapter import *
from functools import lru_cache
@lru_cache(64)
def image(p):
    v=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
    assert v.shape==(144,384,3)
    return np.stack(np.hsplit(v,2))
def scan(i):
    p,d=record(i)
    src=rows(p);start=next(r['mono_ns']for r in src if r['event']=='start')
    if i<3:assert src[0]['task']==ID
    msgs=[q for q in src if q.get('sent')]
    assert len(msgs)==[43,880,899,704][i]
    data={a['stamp']:a for a in rows(d/'inputs.jsonl') if a.get('mode_at_query')=='execute'}
    for j,msg in enumerate(msgs):
        u=data[msg['stamp']]
        pix=np.stack([image(d/v['images']['model'])for v in u['window']])
        seq=[tuple(x['cameras'][k]['sequence']for k in ('external','wrist')) for x in u['window']]
        assert len(seq)==8 and np.all(np.diff(seq,axis=0)==1)
        q=dict(q=u['q'],state_rows=u['plan']['state_rows'],execution=1,mode_at_query='execute')
        yield start,(pix,q,u['history'],seq),msg,u
def decisions(y,t):
    return [[int(j),round(float(t[j]),4),int(y[j])]for j in [0,*changes(y)]]
def baseline(model,i):
    model.reset_history()
    err=[];sg=[];a=[];active=[];dt=[];h=hashlib.sha256()
    for j,(s,args,m,u) in enumerate(scan(i)):
        y=model.predict_window(*args)
        t=model.trace
        assert t['ready']and not t['missing_state_indices']
        h.update(args[0].tobytes())
        if i<3:
            err.append(np.max(np.abs(np.array(y[:6])-m['p'][:6])))
            sg.append(np.max(np.abs(np.asarray(t['jaw_logits'])-u['plan']['jaw_logits'])))
            assert t['pick4_active']==u['plan']['pick4_active']and y[-1]==m['sent'][-1]
        a.append(y);active.append(t['pick4_active']);dt.append((m['mono_ns']-s)*1.e-9)
    assert max(err,default=0.)<.00002 and max(sg,default=0.)<.002
    print('baseline',i+1,len(a),decisions(np.array(a)[:,6],dt),flush=True)
    return np.array(a),np.array(active),dict(input_hash=h.hexdigest(),n=len(a),axis_max_rad=max(err,default=None),logit_max=max(sg,default=None),
        checked_vs_log=len(err),events=decisions(np.array(a)[:,6],dt))
def single(model,i):
    base,old,info=baseline(model,i)
    r=Replay(model);out=[];tr=[];dt=[];seq=[];q=[];meas=[];times=[];raw=[]
    h=hashlib.sha256()
    for j,(s,args,m,u) in enumerate(scan(i)):
        h.update(args[0].tobytes());t0=time.perf_counter()
        y,trace=r.step(*args)
        times.append((time.perf_counter()-t0)*1000.)
        out.append(y);tr.append(trace);dt.append((m['mono_ns']-s)*1e-9)
        q.append(m['q']);meas.append(m['measured_at_send'])
        seq.append(m['stamp']);raw.append(m['sent'])
    assert h.hexdigest()==info['input_hash']
    out=np.array(out);q=np.array(q);dt=np.array(dt)
    assert np.isfinite(out).all() and set(out[:,6]).issubset(set(WIDTH))
    mode=np.array([v['mode'] for v in tr])
    arm=np.array([v['arm']for v in tr])
    active=arm=='jointview'
    transitions=np.flatnonzero(mode=='release')
    transfer=np.flatnonzero(mode=='transfer')
    first=int(transitions[0])if len(transitions)else len(out)
    diff=abs(out[:first]-base[:first])
    assert np.max(diff,initial=0.)<.00002
    obs=np.array([v['observed_mm']for v in tr])
    travel=np.array([v['span']for v in tr])
    logit=np.array([v['logits']if v['logits']is not None else [-999.,-999.]for v in tr])
    d=pose(out[:,:6])-pose(q[:,:6])
    tag=mode=='opening'
    def detail(j):return dict(idx=int(j),sec=round(dt[j],4),observed=round(obs[j],3),pull_mm=round(travel[j],3),values=np.round(logit[j],3))
    def segments(y):return [[int(j),round(dt[j],5),y[j]]for j in [0,*changes(y)]]
    info.update(new=decisions(out[:,6],dt),raw=decisions(np.array(raw)[:,6],dt),mode=segments(mode),releases=[detail(j)for j in transitions],
        transfers=[detail(j)for j in transfer],prefix=first,prefix_max=float(np.max(diff,initial=0.)),exact_prefix=int((diff.max(1)==0).sum()),
        original_pick=int(old.sum()),pickup=int(active.sum()),role_identical=int((old==active).sum()),owner=segments(arm)[:20],
        waiting_motion_mm=pct(np.linalg.norm(d[tag,:3],axis=1))if tag.sum()else None,pred_ms=pct(times[4:]),
        best=int(np.argmax(logit[:,0])),best_score=float(logit[:,0].max()))
    if i==3:assert h.hexdigest()==read(J/'records.json')['records'][5]['images']
    np.savez(D/('trace_%d.npz'%i),base=base,candidate=out,dt=dt,stamp=seq,q=q,meas=meas,mode=mode,active=active,prev=old,obs=obs,
      travel=travel,score=logit,raw=raw,route=[a['part']for a in tr],prior=[a['prior']for a in tr])
    info['private_digest']=sha(D/('trace_%d.npz'%i))
    print(i+1,info['new'],info['mode'][:8],'before',first,'handoff',info['transfers'],flush=True)
    save('field_'+str(i),info)
    return info
@torch.inference_mode()
def main():
    init()
    torch.set_num_threads(1)
    conf=read(D/'lock.json')
    assert station()==conf['model']['station']
    m=JointView(read(S/'profiles.json')[ID])
    res=[]
    with torch.jit.optimized_execution(False):
        for i in range(4):
            res.append(single(m,i))
    assert sum(v['n']for v in res)==2526
    assert station()==conf['model']['station']
    save('field',dict(locked=conf['export'],trials=res,peak_mib=torch.cuda.max_memory_reserved()//1048576,utc=stamp(),hardware_commands=0))
    print('PASS')
if __name__=='__main__':main()