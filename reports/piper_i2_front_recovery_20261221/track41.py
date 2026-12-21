"""Reproject the eight consecutive archived wrist views to the newest observed pose."""
from archive41 import *
from eyes41 import points
from context41 import *
def prior():
    a,v,x=first('train')
    return np.median(x[(a['c']==0)&a['mask']],axis=0)
def train():
    ref=prior()
    A=data('projection')['A']
    a,v,x=first('train')
    ok=(a['c']>=-34)&(a['c']<=0)&a['mask']
    # Visibility reliability from wrist agreement with neighbouring frames.
    idx=np.flatnonzero(ok)
    q0=v[idx,4]
    diff=v[idx,:3]-v[idx-2,:3]-(x[idx,:6]-x[idx-2,:6])@A
    norm=np.sqrt((diff*diff).mean(1))
    # Smooth target proportional to reprojection accuracy, fitted on training data.
    X=np.c_[np.ones(len(idx)),q0-.67,np.log1p(v[idx,5])-np.log(9.)]
    w=-np.log((norm/4.)**2+.05)
    beta=np.linalg.solve(X.T@X+np.diag([0.,1.,3.]),X.T@w)
    put('tracking',ref=ref,A=A,weight=beta)
    emit('optical',beta)
def track(hist,vis,first_shift,model):
    ref,A,beta=[model[k]for k in ('ref','A','weight')]
    z=pose(hist[:,:,:6].reshape(-1,6)).reshape(-1,8,6)
    measured=vis[:,:,:3]+(z[:,7:8]-z)@A
    h0=ref[12:15]+(z[:,7]-ref[:6])@A+first_shift[:,[0,1,0]]
    v=vis[:,:,4]
    # Correlation, size and proximity to the projected initial prior all enter softly.
    conf=beta[0]+(v-.67)*beta[1]+(np.log1p(vis[:,:,5])-np.log(9.))*beta[2]
    decay=np.exp(np.linspace(-.85,0.,8))
    shape=(1.+((measured-h0[:,None])**2).mean(2)/18.**2)**(-2)
    weight=np.exp(conf)*decay*shape
    mu=(measured*weight[:,:,None]).sum(1)
    norm=weight.sum(1)[:,None]
    avg=(mu+h0)/(norm+1.)
    # Robust mean in the coordinate frame of the last image. Occlusion has bounded influence on the fit.
    for _ in range(2):
        d=weight/(1.+((measured-avg[:,None])**2).mean(2)/9.**2)
        avg=((measured*d[:,:,None]).sum(1)+h0)/(d.sum(1)[:,None]+1.)
    return avg
@functools.lru_cache(18)
def tracked_image(seq,content):
    return points(np.frombuffer(content,'uint8').reshape(2,144,192,3))
def extract(pixels,seq):
    return np.stack([tracked_image(tuple(k),f.tobytes())for k,f in zip(seq,pixels)])
def field(i):
    images=np.asarray([extract(packet[0],packet[3]) for j,r,pl,packet,*_ in rows(i)])
    b=data('lite%d'%i);h=b['h'].astype('f').astype(float)
    x=vector(*describe(h),images[:,-1])
    assert np.allclose(images[:,-1],data('visual%d'%i)['pt'])
    initial=np.broadcast_to(shift(x[:1],data('origin')['beta']),(len(x),2))
    u=track(h,images,initial,data('tracking'))
    put('tracks%d'%i,points=images,xyz=u)
    emit(i,'motion',np.abs(np.diff(images[:,-1,:3],axis=0)).max(),np.abs(np.diff(u,axis=0)).max())
if __name__=='__main__':
    train()
    for i in [7,2,5,6,9,8,11,12,1,3,4,10]:field(i)
    emit('COMPLETE')
