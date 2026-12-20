"""Local measurements of the original 640 by 480 views from archived pairs."""
from pathlib import Path
import cv2,hashlib,numpy as np
def analyze(frames):
    def file(i,j=0):return frames/f'snap25_{i}_{j}.jpg'
    def view(i,j=0):
        x=cv2.imdecode(np.frombuffer(file(i,j).read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
        assert x.shape==(480,1280)
        return x
    # Registration is relative to first run, at the same event in the log.
    def match(i,rect,margin):
        x,y,w,h=rect
        a,b=view(0),view(i)
        x0=max(0 if x<640 else 640,x-margin)
        y0=max(0,y-margin)
        v=cv2.matchTemplate(b[y0:y+h+margin,x0:min(640 if x<640 else 1280,x+w+margin)],a[y:y+h,x:x+w],cv2.TM_CCOEFF_NORMED)
        _,score,_,(dx,dy)=cv2.minMaxLoc(v)
        return [x0+dx-x,y0+dy-y,round(score,3)]
    boxes=dict(box=(217,7,143,136),handle=(243,87,89,49),tray=(352,44,134,112),block=(225,246,56,54),
        finger_tip_a=(137,95,64,61),finger_tip_b=(142,137,56,52),wrist_bar=(708,126,116,165),
        wrist_box=(712,25,94,266),wrist_blue=(769,0,152,108),wrist_pink=(912,23,203,154),
        jaw_left=(810,357,132,100),jaw_right=(1059,353,130,103))
    relative={str(i):{k:match(i,r,30 if r[0]<640 else 75) for k,r in boxes.items()}for i in (1,2,7)}
    # For the visible rod, measure the midpoint of its dark horizontal cross-section.
    def measure(i,j):
        frame=view(i,j)[:,640:]
        pts=[]
        for cutoff in (50,57,64):
            for y in range(332,339):
                dark=frame[y-1:y+2].mean(0)<cutoff
                changes=np.diff(np.r_[False,dark,False].astype(int))
                good=[(b-a,(a+b-1)/2)for a,b in zip(np.flatnonzero(changes==1),np.flatnonzero(changes==-1))
                    if 150<a<390 and 14<=b-a<=62]
                if good:pts.append(max(good)[1])
        assert len(pts)>=7,(i,j,pts)
        return dict(case=i,idx=j,rod_px=round(float(np.median(pts)),1),spread=np.percentile(pts,[10,90]).round(1).tolist(),
            n=len(pts),scene=hashlib.sha256(file(i,j).read_bytes()).hexdigest())
    points=[measure(i,j)for i,j in [(0,79),(1,108),(7,72),(0,103),(7,86),(0,106),(0,110),(1,127),(2,120),(7,126)]]
    mids=[]
    for i,j in [(0,79),(7,72),(1,108),(0,106),(1,127)]:
        dark=view(i,j)[393:398,640:].mean(0)<57
        a=np.flatnonzero(dark[:320])[-1];b=np.flatnonzero(dark[395:])[0]+395
        mids.append([(int(i)),int(j),int(a),int(b),round(float((a+b)/2),1)])
    return dict(relative=relative,rod=points,gap=mids,version=cv2.__version__)
