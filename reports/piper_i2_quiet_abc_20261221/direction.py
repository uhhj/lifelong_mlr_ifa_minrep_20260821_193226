"""Two independent offline proxies for the last five seconds of the stalled recordings."""
from field import *
from eyes41 import points
from front41 import pose
def audit(i):
    ref=c.data('demo_train')
    m=(ref['c']==0)&ref['mask']
    anchor=np.median(ref['p'][m],axis=0)
    visual=c.data('visual_train')['pt']
    key=np.median(visual[m,:3],axis=0)
    J=c.data('projection')['A']
    b=trace(i)
    tail=b['t']>b['t'][-1]-5
    src=c.priv(i)
    pred=[r for r in map(json.loads,src.open()) if r.get('sent')]
    wrist=[]
    for r,ok in zip(pred,tail):
        if ok:
            im=cv2.cvtColor(cv2.imread(str(src.with_suffix('')/r['images']['model'])),cv2.COLOR_BGR2RGB)
            wrist.append(points(np.stack(np.hsplit(im,2)))[:3])
    wrist=np.stack(wrist)
    def project(t,x):
        return np.sum(x*t,axis=1)/np.linalg.norm(t,axis=1)
    obs=pose(b['q'][tail,:6])
    out={}
    for letter,name in [('A','A'),('B','Full'),('C','Visual')]:
        data=np.load(D/(name+str(i)+'.npz'))
        end=pose(data['sent'][tail,:6])
        xy=project(anchor[:2]-obs[:,:2],end[:,:2]-obs[:,:2])
        v=project(key-wrist,(end-obs)@J)
        out[letter]=dict(total=len(xy),xy_mm=np.median(xy),xy_pos=int(sum(xy>0)),wrist_px=np.median(v),wrist_pos=int(sum(v>0)),
                   median_z_mm=np.median(end[:,2]-obs[:,2]),jaw_options=np.unique(data['p'][tail,6]))
    return out
if __name__=='__main__':
    write('direction',[audit(i) for i in (5,6)])
