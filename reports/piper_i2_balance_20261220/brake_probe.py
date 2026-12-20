"""Counterfactual sign and magnitude of the drift tradeoff for the suspected slip.
This audit uses future segment annotations. It cannot be used at inference.
"""
from origin import *
from field import *
from references import objective_shift
def probe():
    begin(False)
    rec=Recorded(3);raw=cached('aligned',3)
    seg=val('aligned_series_private')['profiles'][3]['windows']
    b=Trace(rec.sent,seg['gripped'])
    h=numpy(frozen(3)['q'])[:,:,:6].astype(float)
    p=fk(b.q)[0]
    h2=p-fk(h[:,-3])[0]
    h5=p-fk(h[:,-6])[0]
    w,_=kernel(samples('train'))
    rows=[]
    for scale in [0.,.2,.4,.6,.85,1.1]:
        for power in [1,3,5]:
            t=-np.tanh(.5*h2[:,1]/4.7+.5*h5[:,1]/11.)**power
            y=t*scale
            shift=np.zeros((len(y),6));shift[:,1]=y
            pos=objective_shift(b.q,np.zeros_like(b.q),shift)
            a=dict(raw,p=torch.as_tensor(np.c_[pos,numpy(raw['p'])[:,6]]))
            f=forecast(b,a,w,6,'paired',seg['slip'])
            assert f['ok'].all()
            x=[]
            for point in ['command','measured']:
                v=indicators(f[point])
                x.extend([v['push'],v['out'],round(v['absolute'][1],3),round(v['max'][1],2)])
            rows.append([power,scale,*x])
            if scale==0.:break
    assert verify()
    print(rows)
    write('braking_development',dict(example='slip',source=sha(Path(__file__)),values=rows,at=clock()))
if __name__=='__main__':probe()
