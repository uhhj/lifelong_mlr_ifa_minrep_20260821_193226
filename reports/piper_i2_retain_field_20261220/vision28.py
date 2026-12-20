"""Measure projections on unmodified archival pairs. Widths and shifts here are in pixels."""
import cv2, numpy as np,hashlib
from pathlib import Path
def frame(i,j):
 p=Path('snap28_%d_%d.jpg'%(i,j))
 return cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),0)
def reg(a,b,box,dx=14,dy=16,more=0):
 x,y,w,h=box
 x1=max(0,x-dx);y1=max(0,y-dy)
 r=cv2.matchTemplate(b[y1:y+h+dy+more,x1:x+w+dx],a[y:y+h,x:x+w],cv2.TM_CCOEFF_NORMED)
 _,score,_,(u,v)=cv2.minMaxLoc(r)
 def offset(line,j):
  if 0<j<len(line)-1:
   l,m,n=map(float,line[j-1:j+2])
   if 2*m-l-n>1e-6:return .5*(n-l)/(2*m-l-n)
  return 0.
 return np.round([u+x1-x+offset(r[v],u),v+y1-y+offset(r[:,u],v),score],3).tolist()
shellbox=(328,7,55,54)
points=[(308,95,20,17),(310,90,26,22),(313,93,24,18),(276,93,22,20)]
def poses(a,b,m=0):
 return [reg(a,b,shellbox,6,6)]+[reg(a,b,z,16,15,m) for z in points]

frames=[[0,38,90,103,116,125,137,144,145,146,147,148,149,152,153,155,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,179,182,186,190,205,245,246,300,420,454],[0,32,93,109,114,132,135,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,159,160,163,172,180,200,209],[0,38,69,83,101,104,115,119,120,121,122,123,125,127,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,160,165,178,190,200,210,230,260,300,319],[0,34,79,94,104,112,115,116,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,147,152,160,173,180,200,212,268],[0,79,103,106,118,121,124,125,131,145,165,200],[0,108,127],[0,68,80,100,120,124,131,133,138,139,145,150,155,165,170,190,200,212],[0,66,80,99,122,133,136,137,145,152,165,188,190],[0,61,75,97,102,118,124,128,135,138,160],[0,69,81,101,116,125,131,134,139,141,142,144,180],[0,70,83,105,116,135,150,151,154,158],[0,33,72,86,104,119,125,126,127,128,129,130,131,132,134,135,136,137,138,139,140,141,142,143,144,145,146,147,150,155,160,165,170,180,185,190,195,200,205,210,238]]
final=[ [190,246,454],[172,180,209],[190,260,319],[160,200,268],[145,165,200],[127],[155,165,190],[145,152,165],[138,160],[144,180],[154,160],[165,180,190]]
def centre(v):
    marks=[]
    for h in (50,57,64):
        for y in range(332,339):
            dark=v[y-1:y+2].mean(0)<h
            e=np.diff(np.r_[False,dark,False].astype(int))
            viable=[(b-a,(a+b-1)/2)for a,b in zip(np.flatnonzero(e==1),np.flatnonzero(e==-1))
                    if 150<a<390 and 14<=b-a<=62]
            if viable:marks.append(max(viable)[1])
    assert len(marks)>=7
    return [round(float(np.median(marks)),2),np.percentile(marks,[10,90]).round(2).tolist(),len(marks)]
def midpoint(v):
    d=v[393:398].mean(0)<57
    return float((np.flatnonzero(d[:320])[-1]+np.flatnonzero(d[395:])[0]+395)*.5)
def slot(v):
    # Top of housing versus the bright line on the drawer face.
    line=np.mean([np.roll(v[:,x],-int(round(.074*(x-310)))) for x in range(295,337)],0)
    y=65+np.argmin(np.diff(line[65:72]))+1
    dark=y+np.argmin(line[y:y+7])
    k=np.argmax(np.diff(line[y:y+11]))
    return dict(top=int(y),seam=int(k+1) if np.diff(line[y:y+11])[k]>14 else 0,
                darkness=round(float(line[dark]),2))
def analyze(H):
    boxes=dict(cabinet=shellbox,face=(243,87,89,49),wrist_bar=(708,126,116,165),
       wrist_blue=(769,0,152,108),wrist_pink=(912,23,203,154),tip_left=(137,95,64,61),tip_right=(142,137,56,52),
       jaw_left=(810,357,132,100),jaw_right=(1059,353,130,103))
    base=frame(0,0)
    center_samples=[midpoint(frame(i,j)[:,640:])for i,j in [(0,90),(1,93),(2,69),(3,79),(4,79),(5,108),(6,68),(7,66),(8,61),(9,69),(10,70),(11,72)]]
    # The near-140 mm views below show both inside edges free from occlusion.
    ref=float(np.median(center_samples))
    assert max(center_samples)-min(center_samples)<1.
    output=[]
    for i,t in enumerate(H):
        j=int(t.j)
        a=frame(i,0)
        b=frame(i,j)
        x,spread,k=centre(b[:,640:])
        poses_i={k:reg(base,a,r,100 if r[0]>=640 else 24,75 if r[0]>=640 else 24)for k,r in boxes.items()}
        source={};track=[]
        for h in frames[i]:
            p=Path(f'snap28_{i}_{h}.jpg')
            source[h]=hashlib.sha256(p.read_bytes()).hexdigest()
            if h not in [j,*final[i]]:continue
            v=frame(i,h)
            regs=poses(a,v,55 if i in (6,7,8,9,10,11)else 0)
            support=regs[0]
            body=np.median([r[1] for r in regs[1:4]])
            track.append(dict(window=h,fixed=support,handle=regs[1:4],relative=round(float(body-support[1]),3),
                              edge=slot(v)))
        last=[u['relative'] for u in track if u['window']in final[i]]
        output.append(dict(index=i,at=j,initial=poses_i,rod=x,uncertainty=spread,sections=k,delta=round(x-ref,2),
                           relative=round(float(np.median(last)),2),registered=track,
                           scene_digest=hashlib.sha256(str(source).encode()).hexdigest(),checked=len(source)))
    return dict(cases=output,mid=ref,samples=center_samples,opencv=cv2.__version__)
