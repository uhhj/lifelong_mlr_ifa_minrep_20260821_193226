"""Response-window reference using three independent top-camera crops. Evaluation only."""
from project41 import *
import cv2
cv2.setNumThreads(1)
def locate(source,frame,box):
    x,y,w,h=box
    mat=cv2.matchTemplate(frame[:243,225:412],source[y:y+h,x:x+w],cv2.TM_CCOEFF_NORMED)
    _,p,_,(bx,by)=cv2.minMaxLoc(mat)
    return [bx+225-x,by-y,p]
def sample(i):
    b=trace(i)
    u=b['sent'][:,6];j=len(u)-1
    while u[j-1]==5:j-=1
    src=priv(i);d=src.with_suffix('')
    c=[x for line in src.open('rb')if (x:=json.loads(line)).get('sent')]
    def pic(k):return cv2.imread(str(d/c[k]['images']['scene']))
    im=pic(0)
    probes=[(290,102,40,46),(302,116,28,28),(307,87,50,60)]
    rows=np.array([[locate(im,w,r)for r in probes]for w in map(pic,range(j,len(c)))])
    pos=np.median(rows[:,:,:2],1)
    score=np.median(rows[:,:,2],1)
    suffix={}
    for tol in [1,2,3,4]:
        mask=(np.max(abs(pos),axis=1)<=tol)&(score>=.8)
        last=np.flatnonzero(~mask)
        e=0 if not len(last)else last[-1]+1
        suffix[str(tol)]=None if e>=len(pos)else dict(idx=int(e+j),from_request=b['tc'][j+e]-b['ts'][j],at=b['tc'][j+e])
    result=dict(probes=rows[-1],tail_start=j,time=b['ts'][j],budget=30-b['ts'][j],frames=len(rows),suffix=suffix)
    emit(i,j,rows[-1,:,1],suffix['2'])
    return result
if __name__=='__main__':
    out={str(i):sample(i)for i in [1,3,4,10]}
    save('closing_reference',out)
    emit('COMPLETE')
