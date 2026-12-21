"""Paired timing sensitivity. Reuse an episode's motor response shifted to its new release request.
Only the gripper history into the frozen Move3 readout is varied. This deliberately keeps other
measurements and visual features fixed. The optional remaining seconds are not measured outcomes.
"""
from proposal41 import *
from project41 import trace
from counter41 import selected
@torch.inference_mode()
def examine(i,orig,next_,mult,nets,prior,cfg):
    b=trace(i)
    plan=selected(i)
    times=np.asarray([[k['gripper_ns']for k in y['plan']['state_feedback_ns']]for y in plan],dtype=np.int64)
    start=next(j['mono_ns']for line in priv(i).open('rb')if (j:=json.loads(line))['event']=='start')
    # Terminal motor diagnostics cover only the final six seconds. Use full length
    # time-stamped measured samples recorded with the eight-frame state histories.
    samples=np.asarray([[r[6]for r in y['plan']['state_rows']]for y in plan])
    ts,k=np.unique(times.ravel(),return_index=True)
    mm=samples.ravel()[k]
    assert np.allclose(mm[np.searchsorted(ts,times)],samples,atol=1.e-5)
    a0=np.flatnonzero(orig['mode']=='release')[0]
    a1=np.flatnonzero(next_['mode']=='release')[0]
    t0=b['ts'][a0];t1=b['ts'][a1]
    t=(times-start)*1.e-9-t1
    g=(ts-start)*1.e-9-t0
    obs=next_['obs'].copy()
    if mult is None:
        obs[:,15:23][t>=0]=float(obs[a1,22])
    elif mult!=0:
        # Hold the most recent motor sample at the corresponding response time.
        ix=np.searchsorted(g,t[t>=0]/mult,side='right')-1
        assert ix.min()>=0
        obs[:,15:23][t>=0]=mm[ix]
    c=Front(prior,cfg,nets)
    tr=-1
    for j,z in enumerate(obs):
        c.intent.opt=next_['pt'][j:j+1]
        mode,_,_,_=c.cursor.step(z[None],WIDTH.index(next_['hand'][j]),int(next_['part'][j]))
        if mode=='transfer':
            tr=j;break
    ref=np.flatnonzero(orig['used'])[0]
    post=np.flatnonzero(next_['pred'][:,6]==5)
    last=post[post>np.flatnonzero(next_['pred'][:,6]==30)[-1]][0]
    if mult==0:assert tr==ref
    if tr<0:return dict(transfer=None,lead=None,budget=None)
    lead=b['ts'][ref]-b['ts'][tr]
    return dict(transfer=tr,lead=lead,mm=obs[tr,22],budget=30.-b['ts'][last]+lead,send=b['ts'][tr])
def sense(i,k='candidate'):
    cfg=pick();nets=heads(cfg);prior=cal1()
    a=data('base%d'%i);b=data(k+str(i))
    return {name:examine(i,a,b,v,nets,prior,cfg) for name,v in [
        ('fixed',0),('fast',.75),('same',1.),('slower',1.25),('slow',1.5),('stuck',None)]}
if __name__=='__main__':
    torch.set_num_threads(2)
    items={}
    for name in sys.argv[2:]:
        items[name]=b=sense(int(name),sys.argv[1])
        emit(name,[(k,u['transfer'],None if u['lead']is None else round(float(u['lead']),3)) for k,u in b.items()])
    save(sys.argv[1]+'_timing',items)
    emit('COMPLETE')
