"""One low-duty frozen backbone inference per observation. Replay archived packets only.
No CAN, USB, camera, station or window construction. The pacing belongs to the offline job only.
"""
from archive41 import *
import io
from contextlib import redirect_stdout
args=sys.argv[1:]
sys.path.insert(0,str(CON))
sys.argv=['audit',str(S),'installed']
with redirect_stdout(io.StringIO()):
    import validate as v
    from validate import runner,torch
    from handoff_predictor import causal_input
    torch.set_num_threads(2);cv2.setNumThreads(1)
    torch.cuda.set_per_process_memory_fraction(.18)
    assert v.digest(S/v.MODULE)==v.digest(CON/v.MODULE)
    assert v.cfg['quiet']['sha256']==v.QUIET==v.digest(v.WORK/v.cfg['quiet']['path'])
@torch.inference_mode()
def rebuild(model,i,correct,dry=False):
    ref=get('field%d'%i)
    key='repaired' if correct else 'base'
    model.reset_history()
    px=hashlib.sha256()
    rows_out=[]
    peak=[];dt=[];tic=time.monotonic()
    for j,r,plan,packet,alt,fix,t,mh in rows(i):
        pix,q,h,seq=packet
        if correct:q=alt
        px.update(pix.tobytes())
        begin=time.monotonic()
        p=model.predict_window(pix,q,h,seq)
        tr=model.trace
        assert tr['ready'] and tr['history']==8 and tr['incremental_epoch']==15 and tr['quiet_step']==2100
        assert p[-1] in (5.,30.,55.) and np.isfinite(p).all()
        x=model.first._input()[0]
        f=causal_input(x,pix[-1,0],model.pick4.cp)[0]
        pre=tr.get('handoff_parent_target')or tr.get('pick4_parent_target')or p[:6]
        vals=dict(pred=p,obs=f,prior=pre,part=tr['pick4_parent_stage'],hand=tr['pick4_parent_goal'],
          motion=tr['arm_model'],jaw=tr['jaw_logits'],m6=tr['m6_stage'],used=tr['pick4_active'],mode=tr['handoff_mode'],
          vec=tr.get('handoff_motion')or [0.]*6)
        rows_out.append(vals)
        if not correct or j<625:
            peak.append(float(np.max(np.abs(np.asarray(p)-r['p']))))
            assert peak[-1]<2e-6 and p[-1]==r['p'][-1],(i,j,peak[-1])
        dt.append((time.monotonic()-begin)*1000)
        if j%160==0:emit(key,i,j,round(time.monotonic()-tic,2),torch.cuda.max_memory_reserved()//1048576)
        if dry and j==15:
            emit('smoke PASS',max(peak),float(np.median(dt)));return
        # Share the accelerator with existing work. This code is absent from the policy.
        time.sleep(.115)
    a={k:np.asarray([z[k] for z in rows_out])for k in rows_out[0]}
    assert px.hexdigest()==ref['pixels'] and len(rows_out)==ref['n']
    if correct:assert i==1 and a['pred'][625,6]==55.
    put(key+str(i),**a)
    save(key+str(i),dict(n=len(rows_out),pixels=px.hexdigest(),inputs=ref['inputs'],source=ref['log'],arm=hasharray(a['pred']),max_diff=max(peak),
        compared=len(peak),mib=torch.cuda.max_memory_reserved()//1048576,latency=np.percentile(dt,[50,95,100]),elapsed=time.monotonic()-tic))
    emit('verified',key,i,len(rows_out),max(peak))
if __name__=='__main__':
    assert audit()==get('audit')
    with redirect_stdout(io.StringIO()):model=runner.load_policy(v.cfg)
    if not args or 'smoke'in args:rebuild(model,1,False,True)
    for case in (args if args else ['1','correct','3','4','10','8','6','9','2','5','7','11','12']):
        if case=='smoke':continue
        rebuild(model,1 if case=='correct'else int(case),case=='correct')
    emit('COMPLETE')
