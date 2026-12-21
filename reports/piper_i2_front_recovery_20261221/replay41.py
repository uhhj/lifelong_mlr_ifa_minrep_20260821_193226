"""One causal forward pass from images, feedback and original sequence metadata for every sent prediction."""
from engine41 import *
from recovery41 import Recovery,pick
from proposal41 import best
@torch.inference_mode()
def evaluate(model,i,smoke=False):
    model.reset()
    cache=[];logs=[];duration=[]
    px=hashlib.sha256()
    t=time.monotonic()
    start=None
    for j,r,pl,packet,q,fix,ts,mh in rows(i):
        pix,src,h,seq=packet;px.update(pix.tobytes())
        tic=time.perf_counter()
        out,tr=model.forward(pix,q,h,seq)
        duration.append(1e3*(time.perf_counter()-tic))
        assert np.isfinite(out).all() and tr['mm']==out[6] and tr['mm'] in (5.,30.,55.),(i,j,tr['mm'],out[6])
        tr['pred']=out;logs.append(tr)
        if i in (1,3,4,10):
            cache.append(model.ctx)
        if j%220==0:emit('forward',i,j,round(time.monotonic()-t,1),round(duration[-1],1))
        if smoke and j==15:
            assert abs(np.array([k['pred']for k in logs])-data('lite%d'%i)['u'][:16]).max()<2.e-6
            emit('smoke PASS',i,round(float(np.median(duration)),2));return
        time.sleep(.061)
    b={k:np.asarray([z[k]for z in logs])for k in logs[0]}
    rec=get('field%d'%i)
    assert len(logs)==rec['n'] and px.hexdigest()==rec['pixels'] and rec['log']==sha(priv(i))
    assert np.max(abs(b['pt']-data('visual%d'%i)['pt']))<1.e-4
    r=data('repaired1' if i==1 else 'base%d'%i)
    assert np.max(abs(b['obs']-r['obs']))<1.e-5
    if cache and label=='candidate':
        c={k:np.array(z)for k,z in zip(('cmd','full','prev','jaw','active','alpha','q'),zip(*cache))}
        put('intermediate%d'%i,**c)
    put(label+str(i),**b)
    use=np.flatnonzero(b['used'])
    probe=np.flatnonzero(b['pred'][:,6]!=r['pred'][:,6])
    meta=dict(n=len(logs),pixels=px.hexdigest(),inputs=rec['inputs'],source=rec['log'],arm=hasharray(b['pred']),
        mib=torch.cuda.max_memory_reserved()//1048576,latency=np.percentile(duration,[50,95,100]),elapsed=time.monotonic()-t,
        on=int((b['mix']>0).sum()),used=int(use[0]) if len(use)else None,corrected=len(rec['repairs']),changes=len(probe))
    save(label+str(i),meta)
    emit('verified',i,len(logs),'on',meta['on'],'used',meta['used'],'diff',len(probe),'mib',meta['mib'])
if __name__=='__main__':
    assert audit()==get('audit')
    label='final' if 'final'in args else 'candidate'
    if label=='final':
        args.remove('final')
        cfg=best()
        impl=get('selection')
        assert cfg==impl['config']
        for k,digest in impl['files'].items():assert sha(D/k)==digest,k
    else:cfg=pick()
    with redirect_stdout(io.StringIO()):mdl=Recovery(runner.load_policy(v.cfg),cfg)
    if not args or 'smoke'in args:evaluate(mdl,1,True)
    for name in args or ['1','3','4','10','6','9','8','2','5','7','11','12']:
        if name!='smoke':evaluate(mdl,int(name))
    emit('COMPLETE')
