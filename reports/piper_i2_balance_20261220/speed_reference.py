"""Diagnostic of past camera samples versus command onset on the empty segment.
These artificial replacements apply to a marked interval only. No controller use.
"""
from origin import *
from field import *
from references import objective_shift
class HistoryTarget:
    mode='diagnostic'
    def __init__(self,mix,lead,reach):
        self.mix=mix;self.lead=lead;self.reach=reach
    def predict(self,v,h):
        q=numpy(h[:,:,:6]).astype(float)
        y=fk(q[:,[0,2,4,5,6,7]].reshape(-1,6))[0][:,1].reshape(-1,6)
        quick=.5*(y[:,-1]-y[:,-3])
        slow=.2*(y[:,-1]-y[:,1])
        end=y[:,-1]-y[:,-2]
        avg=.66*quick+.34*end
        dy=self.reach*np.tanh(((1.+self.lead)*avg-self.lead*slow)*self.mix/self.reach)
        shift=np.zeros((len(q),6));shift[:,1]=dy
        p=objective_shift(q[:,-1],np.zeros((len(q),6)),shift)
        return p,np.zeros(len(q),dtype=int),torch.zeros(len(q),1)
@torch.inference_mode()
def test():
    begin()
    w,_=kernel(samples('train'))
    r=Record(3,val('aligned_series_private')['profiles'][3]['windows'])
    b=r.b
    rec=Recorded(3)
    rows=[]
    for speed in [0.,.16,.33,.53,.77,1.]:
        for slope in [0.,1.,2.5,4.,6.]:
            model=HistoryTarget(speed,slope,1.6)
            ref=r.use('aligned')
            new,mode,z=model.predict(None,r.q)
            a=dict(ref,z=z,p=torch.as_tensor(np.c_[new,numpy(ref['p'])[:,6]]),component=torch.tensor(mode))
            ix=slice(*r.windows['slip'])
            x,_=projected(rec,a)
            d=indicators(displacement(b.m,x[:,:6])[ix])
            f=roll(model,r,a,w,'slip',6)
            assert f['ok'].all()
            fields=[round(speed,2),slope,d['push'],round(d['absolute'][1],2)]
            for key in ['command','measured']:
                stats=indicators(f[key])
                fields+=[stats['push'],stats['out'],round(stats['absolute'][1],2)]
            print(fields,flush=True)
            rows.append(fields)
            if speed==0:break
    assert verify()
    write('speed_reference',dict(measurements=rows,source=sha(Path(__file__)),at=clock()))
if __name__=='__main__':test()
