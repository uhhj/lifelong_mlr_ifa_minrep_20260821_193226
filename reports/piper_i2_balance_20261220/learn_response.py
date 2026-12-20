"""Estimate the response of aligned during previous pulls from training episodes alone.
Cross-validation and evaluation recordings never supply labels for this fit.
"""
from origin import *
from contexts import *
def learn(b):
    assert b.sp=='train'
    n=b.true_n
    starts=numpy(b.h_seq[:n,0])
    ix=numpy(b.h_seq[:n])
    v=b.before[b.h_seq[:n]]
    chosen=b.h_all[:n]
    @torch.no_grad()
    def response(k):
        q=b.q[ix.ravel()]
        step=numpy(v).reshape(-1,6)
        goal=np.zeros((len(q),6))
        goal[:,2]=float(k)
        upd=inverse(q+step,goal)
        return numpy(b.h_roll(v+gpu(upd).float().reshape(v.shape),chosen)[0])
    u=response(0)
    slope=(response(.6)-response(-.6))/1.2
    z=u[:,1,2];scale=slope[:,1,2]
    # Smooth inverse-response teacher. Do not propagate rare outliers to
    # every shifted training example. These labels never run in inference.
    w=scale**2/(scale**2+.6)
    aim=-z*scale/(scale**2+.6)
    data=[]
    d=b.loc[starts,1]
    for l,h in [(60,95),(95,120),(120,145),(145,165),(165,180),(180,190),(190,200),(200,210),(210,230)]:
        m=(d>l)&(d<=h)
        if m.any():data.append([l,h,int(m.sum()),*rnd([d[m].mean(),z[m].mean(),scale[m].mean(),aim[m].mean()])])
    # The next six calls should share the correction under a drifting camera.
    # Attribute most of the effect to calls 1 and 2 given the learned response.
    core=b.loc[ix[:,:3],1].mean(1)
    x=numpy(b.slow[starts])[:,2]
    ref=np.arange(-40.,380.,1.)
    rows={}
    for sigma in [7.,13.,22.]:
        kernel=np.exp(-.5*((core[None]-ref[:,None])/sigma)**2)*w[None]
        y=(kernel@(1.48*np.tanh(aim/1.48)))/(kernel.sum(1)+3.)
        rows[str(int(sigma))]=dict(depth=ref.tolist(),fit=y.tolist(),mean=rnd(y.mean()),
           min=rnd(y.min()),max=rnd(y.max()))
    return dict(summary=data,n=n,kernel=rows,first_derivative=rnd(np.percentile(scale,[10,50,90])),
        reference=BASE_SHA,hash=sig(starts),at=clock())
def teacher(b,w):
    meta=result('training_response')
    assert meta['reference']==BASE_SHA
    table=meta['kernel'][str(w)]
    pts=b.loc[:,1]
    return gpu(np.interp(pts,table['depth'],table['fit'])).float()
if __name__=='__main__':
    begin()
    head=source_model().policy_head
    b=Context('train',head)
    d=learn(b)
    assert verify()
    write('training_response',d)
    print(d['summary'])
    print('PASS TEACHER')
