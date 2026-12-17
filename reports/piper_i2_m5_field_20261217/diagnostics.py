from inputs import *
import hashlib,time
K=key.replace('M4','M5')
F=[f for f in sorted(logs.glob("20261217_*"+K+".jsonl")) if f.name[9:15] in ['164518','164728','164859','165020']]
def stamp(r,start):
    return time.strftime('%H:%M:%S',time.localtime((r[0]['wall_ns']+start['mono_ns']-r[0]['mono_ns'])*1e-9))
from preview import scene
def initial(f):
    return scene(f,get(f)[2][0])[1]
def displacement(ref,im):
    detector=cv2.SIFT_create()
    keys,features=detector.detectAndCompute(ref,None)
    second,desc=detector.detectAndCompute(im,None)
    matches=cv2.BFMatcher().knnMatch(features,desc,k=2)
    pts=np.array([[*keys[m.queryIdx].pt,*second[m.trainIdx].pt]for m,n in matches if m.distance<.76*n.distance and keys[m.queryIdx].pt[1]<320])
    if len(pts)<6:return None
    d=pts[:,2:]-pts[:,:2]
    A,inliers=cv2.estimateAffinePartial2D(pts[:,:2].copy(),pts[:,2:].copy(),method=cv2.RANSAC,ransacReprojThreshold=6.)
    if A is None:return None
    return dict(count=int(inliers.sum()),all=len(pts),median=field(np.median(d[inliers.ravel()==1],axis=0)),angle=field(np.rad2deg(np.arctan2(A[1,0],A[0,0]))))
res=[]
for f in F:
    t,q,p,x,c,g,a,h=calc(f)
    im=initial(f)
    jump=[i for i,v in enumerate(h) if v['plan']['solve_reason']=='window_changed']
    bad=[]
    for i in np.flatnonzero(q[:,6]<=0):
        hits=[b for b,v in enumerate(h) if v['plan']['recomputed'] and any(w['stamp']==h[i]['stamp'] for w in v['window'])]
        bad.append([int(i),hits,field(q[i-1:i+2,6]),int(c[i]),field(a[i]['measured_at_send'][6])])
    mom=rd(f.with_suffix('')/'pika_motor_history.json')
    mot=np.array(mom['rows'])
    faults=mot[(mot[:,1]<=0)|(np.abs(mot[:,4])>10000)]
    st=get(f)[1]
    early=np.flatnonzero(t<2)
    u=early[np.argmin(x[early,1])]
    pts=[]
    for sec in [.5,1,2,3,4]:
        j=np.argmin(abs(t-sec))
        pts.append([field(x[j]),field(q[j,6])])
    res.append(dict(reset=jump,glitch=bad,motor_bad=field([(r[0]-st['mono_ns'])*1e-9 for r in faults]),
        dy_min=field(x[u,1]-x[0,1]),min_t=field(t[u]),first4s=pts,
        object_features=displacement(initial(files[0]),im),
        elapsed_grip=[field(t[int(g[-2])]-t[i]) for i in g if p[i,6]==5 and i>310],
        skipped_replans=sum(int(v['plan']['advance']>1)for v in h),
        phase_missing=sum(bool(v['plan']['missing_state_indices'])for v in h)))
f=next(logs.glob('20261217_164625*'+K+'.jsonl'))
r=rows(f)
assert not any(v.get('event')=='start' for v in r)
info=dict(name=f.name[:15],end=r[-1]['detail'],predictions=len(r)-2,last_valid=field(np.rad2deg(r[-2]['q'][:6])),
          writes=sum(bool(v.get('pika_write_sent')) for v in r))
print(json.dumps([res,info]))