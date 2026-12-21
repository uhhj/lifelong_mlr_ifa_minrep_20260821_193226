"""Paired log inputs. Use only already delivered measurements, and previous valid motor positions."""
from sensor41 import *
import cv2,functools
cv2.setNumThreads(1)
@functools.lru_cache(32)
def picture(p):
    v=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
    assert v.shape==(144,384,3)
    return np.stack(np.hsplit(v,2))
def rows(i):
    p=priv(i);d=p.with_suffix('')
    with p.open('rb')as f:
        lines=[json.loads(l) for l in f if l.strip()]
    sent=[r for r in lines if r.get('sent')]
    start=next(x['mono_ns']for x in lines if x['event']=='start')
    db={x['stamp']:x for b in (d/'inputs.jsonl').open('rb')if b'"execute"' in b and (x:=json.loads(b))['mode_at_query']=='execute'}
    motor=read(d/'pika_motor_history.json')['rows']
    mh=WidthHistory()
    z=0
    for j,r in enumerate(sent):
        v=db[r['stamp']];pl=v['plan'];w=v['window']
        seq=[tuple(x['cameras'][role]['sequence']for role in ('external','wrist'))for x in w]
        assert len(seq)==8 and (np.diff(seq,axis=0)==1).all()
        h=v['history'];state=pl['state_rows'];meta=pl['state_feedback_ns']
        assert len(h)==len(meta)==len(state)==8 and np.all(np.diff(h)>0)
        assert len(set(k['gripper_ns'] for k in meta))>0
        while z<len(motor)and motor[z][0]<=meta[-1]['gripper_ns']:
            mh.ingest(motor[z]);z+=1
        q=dict(q=v['q'],state_rows=state,execution=1,mode_at_query='execute')
        rep,fix=mh.frame(q,h,meta)
        pix=np.stack([picture(d/b['images']['model'])for b in w])
        yield j,r,pl,(pix,q,h,seq),rep,fix,(r['stamp']-start)*1.e-9,mh
def archive(i):
    pts=[];a=[];cmd=[];hist=[];feedback=[];time=[];time0=[];phase=[];raw=[];mode=[];fixes=[]
    px=hashlib.sha256()
    for j,r,pl,args,q,fix,t,mh in rows(i):
        pixels,obs,h,seq=args
        pts.append(pixels[-1]);px.update(pixels.tobytes())
        a.append(r['p']);cmd.append(r['sent'])
        b=np.array(q['state_rows'],float);b[:,6]*=.001
        hist.append(b);time.append(t);time0.append(r['mono_ns']);feedback.append(r['measured_at_send'])
        phase.append([pl['pick4_active'],pl['m6_stage'],pl['pick4_parent_stage'],pl['pick4_parent_goal'],pl['settle_hold'],pl['settle_recent'],pl['settle_loss']])
        raw.append(pl['jaw_logits']);mode.append(pl['arm_model'])
        if fix:fixes.append([j,[[u,gap,w]for u,gap,_,w in fix]])
    b=dict(views=np.asarray(pts),h=np.asarray(hist),u=np.asarray(a),sent=np.asarray(cmd),feedback=np.asarray(feedback),t=np.array(time),
           ns=np.array(time0),phase=np.array(phase),mode=np.asarray(mode),jaw=np.array(raw))
    put('field'+str(i),**b)
    p=priv(i);d=p.with_suffix('')
    res=dict(log=sha(p),inputs=sha(d/'inputs.jsonl'),motor=sha(d/'pika_motor_history.json'),pixels=px.hexdigest(),n=len(a),
         repairs=fixes,marked=[a[1] for a in mh.identified],ref=hasharray(b['u']))
    save('field'+str(i),res)
    emit(i,res['n'],res['marked'],len(fixes))
if __name__=='__main__':
    audit0=get('audit')
    for i in range(1,13):
        assert sha(priv(i))==audit0['episode'][i-1]
        archive(i)
    emit('COMPLETE')
