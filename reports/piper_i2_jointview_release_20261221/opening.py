"""Measure the drawer in the overhead view relative to the cabinet lip. No device or SDK object."""
import json,sys,hashlib
from pathlib import Path
import cv2,numpy as np
cv2.setNumThreads(1)
SOURCES=["20261221_144059","20261221_144800","20261221_144937","20261217_205040","20261221_125006","20261221_125412","20261221_125531","20261221_125656","20261221_125826"]
def lines(p):return [json.loads(b)for b in p.open('rb')if b.strip()]
def extract(image):
    # At x=300. Split the drawer into stripes for sensitivity to occlusion.
    g=cv2.cvtColor(image[:185,:430],cv2.COLOR_BGR2GRAY)
    out=[]
    for xa,xb in ((264,276),(277,290),(291,303)):
        gx=np.arange(xa,xb)
        gy=np.arange(55,164)[:,None]+np.rint(.08*(gx-300)).astype(int)
        a=np.median(g[gy,gx],axis=1)
        d=a[:-2]-a[2:]
        top=np.argmax(d[7:21])+7
        # Leading edge of the drawer panel. The dark handle is lower in the view.
        valid=[j for j in range(top+24,98)if d[j]>12 and d[j]>=d[j-1] and d[j]>d[j+1] and a[j]>120 and a[j+2]>78 and a[j+1:j+6].mean()>74]
        if not valid:out.append([int(top+56),None,0]);continue
        j=valid[0]
        def center(i):
            l,z,r=d[i-1:i+2]
            return i+.5*(r-l)/max(1e-5,2*z-r-l)
        out.append([round(center(top)+56,2),round(center(j)-center(top),2),int(d[j])])
    return out
def main(folder):
    results=[]
    for i,stamp in enumerate(SOURCES):
        log,=folder.glob(stamp+'_*I2-*.jsonl');d=log.with_suffix('')
        sent=[r for r in lines(log) if r.get('sent')];out=[]
        h=hashlib.sha256()
        bounds=[(0,42),(195,668),(263,898),(170,257),(170,326),(175,350),(160,308),(210,394),(220,515)]
        start,end=bounds[i]
        for j in range(start,min(len(sent),end+1),1 if i<4 else 2):
            a=(d/sent[j]['images']['scene']).read_bytes()
            h.update(a)
            rgb=cv2.imdecode(np.frombuffer(a,np.uint8),cv2.IMREAD_COLOR)
            assert rgb.shape[:2]==(480,1280)
            out.append([j,extract(rgb)])
        results.append(dict(hash=h.hexdigest(),samples=out))
    print(json.dumps(results))
if __name__=='__main__':main(Path(sys.argv[1]))
