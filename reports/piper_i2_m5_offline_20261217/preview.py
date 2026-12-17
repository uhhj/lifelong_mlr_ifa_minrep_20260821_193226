"""Diagnostics on stationary preview, measured arm, wrist and external landmarks."""
from inputs import *
def scene(f,row):
    im=cv2.imread(str(f.with_suffix('')/row['images']['scene']),0)
    return im[:,:640],im[:,640:]
def match(a,b,box,dx,dy):
    x,y,r,t=box
    l,h=max(0,x-dx),max(0,y-dy)
    score=cv2.matchTemplate(b[h:t+dy,l:r+dx],a[y:t,x:r],cv2.TM_CCOEFF_NORMED)
    _,val,_,(i,j)=cv2.minMaxLoc(score)
    return [i+l-x,j+h-y,round(val,3)]
def audit():
    ref=scene(files[0],get(files[0])[2][0])
    out=[]
    for f in files:
        r,st,a,h=get(f)
        seq=[v for v in r if v.get('mode')=='preview' and 'q' in v]
        start=np.asarray(a[0]['q'])
        sel=[v for v in seq if np.linalg.norm(np.rad2deg(np.asarray(v['q'])[:6]-start[:6]))<.2]
        def look(v):
            top,w=scene(f,v)
            return [match(ref[j],im,b,x,y)for j,im,b,x,y in [
             (0,top,(248,65,331,132),50,50),(0,top,(80,114,209,216),65,70),
             (1,w,(39,123,169,254),52,140),(1,w,(255,14,415,122),52,140),
             (1,w,(108,359,243,463),65,38),(1,w,(389,360,531,457),65,38)]]
        out.append(dict(stationary=len(sel),first=look(sel[0]),middle=look(sel[len(sel)//2]),last=look(a[0]),
            start_pose=field(np.rad2deg(start[:6])),width=field(start[6])))
    dump('preview.json',out)
    return out
if __name__=='__main__':print(json.dumps(audit()))
