"""Isolate the late jaw feedback after the original preparation close while retaining the recorded upstream features."""
from common41 import *
import torch
sys.path.insert(0,str(S))
sys.path.insert(0,str(BASE))
from release5 import Place
from project41 import trace
torch.set_num_threads(2)
def load(i):
    a=data('intermediate%d'%i)
    b=data('lite%d'%i)
    a['pred']=data('candidate%d'%i)['pred']
    with np.load(D/('field%d.npz'%i))as f:
        a['im']=f['views'][:,1]
    a['t']=trace(i)['t']
    a['ref']=b['u'][:,6]
    cube=np.flatnonzero(a['ref']==30)
    a['open']=cube[-1]+1
    a['post']=a['open']+np.flatnonzero(a['ref'][a['open']:]==5)[-1]
    while a['ref'][a['post']-1]==5:a['post']-=1
    a['rows']=np.array([[k['gripper_ns']for k in d['plan']['state_feedback_ns']]for d in selected(i)])
    a['mono']=np.array([j['send_started_ns']for b in priv(i).open('rb')if (j:=json.loads(b)).get('sent')])
    return a
def selected(i):
    b=priv(i)
    idx={j['stamp']:j for y in (b.with_suffix('')/'inputs.jsonl').open('rb')if b'"execute"'in y and (j:=json.loads(y)).get('mode_at_query')=='execute'}
    return [idx[j['stamp']]for y in b.open('rb')if (j:=json.loads(y)).get('sent')]
@torch.inference_mode()
def replay(a,place,delay=None,extra=None):
    pred=[];post=[]
    place.reset()
    if extra is not None:extra.reset()
    for k,q in enumerate(a['q']):
        x=a['full'][k].copy();v=q.copy()
        if delay is not None:
            p=a['open']if delay[0]=='jam'else a['post']
            m=a['rows'][k]>=a['mono'][p]
            if m.any():
                x[0,-56:].reshape(8,7)[m,6]=delay[1]/1000.
                v[6]=x[0,-1]*1000.
        y=place.step(a['cmd'][k],a['im'][k],x,a['prev'][k],a['jaw'][k],a['active'][k],a['alpha'][k],v)
        current=a['cmd'][k].copy()if not place.active else y.copy()
        if extra is not None and place.prob is not None:
            current=extra.apply(current,place,x)
        post.append([0.]*4 if place.prob is None else place.prob.tolist())
        pred.append(current)
    return np.array(pred),np.array(post)
def report(i,place):
    a=load(i)
    for delay in (None,('open',55.),('jam',35.)):
        y,p=replay(a,place,delay)
        if delay is None:
            k=np.flatnonzero(a['active'])[0]
            assert abs(a['pred'][k:]-y[k:]).max()<1.e-6
        ix=np.flatnonzero((np.arange(len(y))>=a['open'])&(y[:,6]==5))
        emit(i,delay,'open',a['open'],'original',a['post'],'first',ix[:1].tolist(),'max',round(p[a['open']:,3].max(),3))
if __name__=='__main__':
    place=Place()
    for i in sys.argv[1:]:report(int(i),place)
    emit('COMPLETE')
