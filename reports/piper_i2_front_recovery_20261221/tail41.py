"""Stress the frozen placement readout with gripping or open-width observations.
This is a conditional tail probe, not a simulated failure rate."""
from counter41 import *
from project41 import pose
def stress(i,place):
    a=load(i);t=trace(i)
    first=a['open'];stop=a['post']
    q=pose(t['q'])
    out={}
    for name,delay in [('original',None),('stay_open',('open',55.)),('block',('jam',35.))]:
        y,p=replay(a,place,delay)
        if name=='original':
            k=np.flatnonzero(a['active'])[0]
            assert np.max(abs(a['pred'][k:]-y[k:]))<1.e-6
        ix=np.flatnonzero((np.arange(len(y))>=first)&(y[:,6]==5))
        f=np.arange(len(y))
        z=pose(y)[:,2]-q[:,2]
        valid=(f>=first)&(f<stop)
        up=np.flatnonzero(valid&(z>2.))
        out[name]=dict(close=int(ix[0])if len(ix)else None,requested=int((y[valid,6]==5).sum()),
            up=int(up[0])if len(up)else None,up_n=len(up),n=int(valid.sum()),dz_max=z[valid].max())
    return out
if __name__=='__main__':
    x=Place()
    score={}
    for i in (1,3,4,10):
        score[str(i)]=v=stress(i,x);emit(i,v['stay_open']['close'],v['block'])
    save('tail_stress',score)
    emit('COMPLETE')
