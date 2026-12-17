"""Quantify effect of replacing future send time by causal image time."""
from stage7 import *
sys.path.insert(0,str(OFF))
from flow7 import pairedmix
from paired7 import dispatch,restored,fk
from common import *
from stage7 import *
if __name__=='__main__':
    result=[]
    net=restored('meas')
    m=read(OFF/'candidate.json')['arm_after_release']
    args=(net,m['ratio'],m['rate'],np.load(OFF/m['reference'])['ref'])
    for k,f in enumerate(F,1):
        z=dict(np.load(OFF/f'field_{k}.npz'))
        _,_,a,h=get(f)
        t=np.array([v['predicted_ns']for v in h])
        v=pairedmix(z,*args)
        r=pairedmix(dict(z,dt=np.diff(t,prepend=t[0])*1e-9),*args)
        p,q=[dispatch(z,y)[:,:6] for y in (v,r)]
        delta=np.linalg.norm(fk(p)[0]-fk(q)[0],axis=1)
        assert np.array_equal(v[:,6],r[:,6])
        result.append(dict(k=k,max_raw_deg=float(np.rad2deg(abs(v[:,:6]-r[:,:6]).max())),
           max_command_deg=float(np.rad2deg(abs(p-q).max())),max_tip_mm=float(delta.max()),
           p95_tip_mm=float(np.percentile(delta,95))))
    write(B/'clock.json',result)
    print('done',flush=True)
