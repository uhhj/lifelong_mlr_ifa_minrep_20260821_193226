"""Check visible block translation during each eight-second hold in archived wrist images."""
import json,sys
from pathlib import Path
import cv2
import numpy as np
root,out=map(Path,sys.argv[1:])
records=[json.loads(s) for s in (root/"live.jsonl").read_bytes().splitlines()]
holds=[r for r in records if r["event"]=="block_hold_pass"]
frames=[json.loads(l)[:2] for l in (root/"block_video.jsonl").read_bytes().splitlines()]
cap=cv2.VideoCapture(str(root/"block.avi"))
# Encompasses the front upper edge and the grain of the block, inside the two finger pads.
x,y,w,h=310,369,72,46
radius=18
result=[]
for hold in holds:
    seq=[i for i,t in frames if hold["start_ns"]<=t<=hold["end_ns"]]
    cap.set(cv2.CAP_PROP_POS_FRAMES,seq[0]); shifts=[];scores=[]
    assert seq==list(range(seq[0],seq[-1]+1))
    for j,i in enumerate(seq):
        ok,im=cap.read();assert ok
        gray=cv2.cvtColor(im[:,640:],cv2.COLOR_BGR2GRAY)
        if j==0:template=gray[y:y+h,x:x+w].copy()
        area=gray[y-radius:y+h+radius,x-radius:x+w+radius]
        corr=cv2.matchTemplate(area,template,cv2.TM_CCOEFF_NORMED)
        _,score,_,point=cv2.minMaxLoc(corr)
        shifts.append([point[0]-radius,point[1]-radius]);scores.append(score)
    result.append(dict(cycle=hold["cycle"],frames=len(seq),max_abs_xy_px=np.max(np.abs(shifts),axis=0).tolist(),
                       min_template_score=round(min(scores),4),last_xy_px=shifts[-1]))
cap.release()
out.write_text(json.dumps(dict(roi_xywh=[x,y,w,h],search_radius_px=radius,holds=result),indent=2)+"\n")
print(result)
