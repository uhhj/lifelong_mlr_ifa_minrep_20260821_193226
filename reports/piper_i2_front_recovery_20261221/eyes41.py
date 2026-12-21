"""Causal RGB features on the two native model views. Units are model pixels."""
from common41 import *
import cv2
cv2.setNumThreads(1)
def templates():
    y,x=np.mgrid[-9:26,-21:14].astype('f')
    masks=[]
    for m in (.0,.22,.46):
        z=np.exp(-.5*(np.minimum(np.sqrt(y*y+np.maximum(x,0)**2),np.sqrt((x+y*m)**2+np.minimum(y,0)**2))/3.2)**2)
        masks.append((z-z.mean()).astype('f'))
    return masks
K=templates()
def target(img):
    # Localize the elbow and shank. Soft nearby votes over slope candidates.
    gray=cv2.cvtColor(img,cv2.COLOR_RGB2GRAY).astype('f')
    win=gray[20:135,8:175]
    dark=1./(1.+np.exp((win-66.)/10.))
    weights=np.stack([cv2.matchTemplate(dark,t,cv2.TM_CCOEFF_NORMED) for t in K])
    yy,xx=np.unravel_index(weights.max(0).argmax(),weights.shape[1:])
    sub=weights[:,max(0,yy-4):yy+5,max(0,xx-5):xx+6]
    w=np.exp((sub-sub.max())*25.)
    w/=w.sum()
    u=29+max(0,xx-5)+w.sum((0,1))@np.arange(sub.shape[2])
    v=29+max(0,yy-4)+w.sum((0,2))@np.arange(sub.shape[1])
    slope=w.sum((1,2))@np.array([0.,.22,.46])
    # Independent centre of the dark shaft on the approach, above the fingers.
    strip=dark[69:81,38:144]
    axis=np.arange(46,152)
    contrast=strip.mean(0)
    center=u-slope*(95-v)
    a=np.exp(-.5*((axis-center)/9)**2)*contrast
    xc=(a@axis+.005*center)/(a.sum()+.005)
    return [u,v,xc,slope,float(weights.max()),a.sum()]
def opening(img):
    # Measure the moving panel and exposed wood in a strip that is normally clear of the arm.
    cut=img[11:55,76:96].astype('f')
    h=np.mean(cut,1)
    warm=h[:,0]-h[:,2]
    gray=h.mean(1)
    u=warm[7:32]
    y=np.arange(18,43)
    likelihood=1./(1.+np.exp(-(u-30.)/5.))
    rim=gray[9:36]
    edge=rim[3:]-rim[:-3]
    weights=np.exp((edge-edge.max())/8.)
    est=weights@np.arange(21,45)/weights.sum()
    return np.r_[likelihood.sum(),est,warm[7:28].reshape(7,3).mean(1),gray[7:28].reshape(7,3).mean(1)]
def points(img):return np.r_[target(img[1]),opening(img[0])]
def smooth(a):
    # Backward three-sample finite impulse response on position estimates only.
    return .55*a+.30*a[np.maximum(np.arange(len(a))-1,0)]+.15*a[np.maximum(np.arange(len(a))-2,0)]
def demos(split):
    a=data('demo_'+split);e=a['e'];img=np.load(C/'images.npy',mmap_mode='r')
    features=np.zeros((len(e),22))
    for k in np.unique(e):
        idx=np.where((e==k)&(a['r']<=35))[0]
        for i in idx:
            features[i]=points(img[a['j'][i]].transpose(0,2,3,1).copy())
    put('visual_'+split,pt=features)
    emit(split,'pts',len(features))
def field(i):
    a=data('field'+str(i));pt=np.asarray([points(f)for f in a['views']])
    put('visual'+str(i),pt=pt)
    emit('record',i,len(pt))
if __name__=='__main__':
    for k in sys.argv[1:]:
        if k=='field':
            for i in range(1,13):field(i)
        else:demos(k)
    emit('COMPLETE')
