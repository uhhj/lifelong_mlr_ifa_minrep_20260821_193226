"""Compute translations of overhead reference patches across snapshots. No control interface."""
import cv2, numpy as np, base64, json
from pathlib import Path
import sys
def landmarks(images):
    regions = dict(blue_marker=(165,65,36,42), housing=(143,63,85,74),
                   clamp=(8,226,78,55), handle=(232,78,95,48),
                   plate=(70,225,60,76), tray_corner=(330,129,73,61))
    assert len(images)==4 and all(im.shape==(480,1280,3) for im in images)
    output={}
    for tag,(x,y,w,h) in regions.items():
        template=images[0][y:y+h,x:x+w]
        xx,yy=max(x-55,0),max(y-55,0)
        results=[]
        for im in images[1:]:
            search=im[yy:y+h+55,xx:x+w+55]
            match=cv2.matchTemplate(search,template,cv2.TM_CCOEFF_NORMED)
            _,score,_,(u,v)=cv2.minMaxLoc(match)
            results.append([u+xx-x,v+yy-y,round(score,4)])
        output[tag]=results
    return output
if __name__=='__main__':
    images=[cv2.imdecode(np.frombuffer(base64.b64decode(s),np.uint8),1) for s in json.loads(Path(sys.argv[1]).read_bytes())]
    print(json.dumps(landmarks(images)))
