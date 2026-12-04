"""Visible-pad image measurements audited in native 640x480 archive frames."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from geometry import data, read

# Distal, opposing inner pad edges read on the original contact images with a
# contrast-only enlargement. None marks occlusion or an indistinct distal corner.
TIPS={
'221119':((229,356),(267,361)), '221609':((238,357),(270,361)),
'221713':((223,368),(255,369)), '221729':((225,360),(259,363)),
'222138':(None,(253,363)), '222344':((222,360),(254,365)),
'222446':(None,(256,372)), '222502':((225,359),(258,365)),
'160755':(None,(250,355)), '160959':((227,353),(271,359)),
'162034':((221,337),(254,342)), '162802':((223,349),(255,356)),
'163019':((228,351),(260,357)), '163053':(None,(255,354)),
'163120':((235,354),(269,361)), '163223':((231,347),(270,354)),
'163253':((229,364),(263,368)), '163321':(None,(263,348))}

# Independent reads on the close-command frame when the corner was visible
# there but the backwards track through moving adjacent pads did not survive.
CLOSE_READS = {
 '221119':(None,(279,362)), '221713':((214,369),None),
 '221729':((217,360),(275,363)), '222344':((213,357),None),
 '160755':((206,343),None), '160959':((217,356),(280,362)),
 '162034':((213,335),(269,344)), '162802':(None,(270,355)),
 '163019':((217,349),(278,357)), '163053':((210,344),(268,353)),
 '163120':((231,352),None), '163223':(None,(277,353)),
 '163321':((214,339),(274,349))}


def track(files,k,j,point):
    using = np.array([[point]],dtype=np.float32)
    gray=lambda i: cv2.imread(str(files[i]),cv2.IMREAD_GRAYSCALE)
    current=gray(k)
    step=int(np.sign(j-k))
    for idx in (range(k+step,j+step,step) if step else []):
        following=gray(idx)
        opts=dict(winSize=(15,15),maxLevel=2)
        dest,ok,_=cv2.calcOpticalFlowPyrLK(current,following,using,None,**opts)
        back,rev,_=cv2.calcOpticalFlowPyrLK(following,current,dest,None,**opts)
        if not ok.item() or not rev.item() or np.linalg.norm(back-using)>1.0:return None
        current,using=following,dest
    return using.ravel().astype(float).round(1).tolist()


def measure(work,geo,trial,out):
    episodes, labels, stamps, _, _, _, lookup=data(work,geo,trial)
    results=[]; sheets=[]
    for e in episodes:
        row=labels[e['id']]
        if np.linalg.norm(np.array(row['uv'])-[247,342])>10:continue
        key=e['id'].split('_')[1]
        files=lookup(work,e,stamps[e['start']:e['stop']])
        k,j=row['contact_index'],row['close_index']
        tips=TIPS[key]
        before=[track(files,k,j,p) if p else None for p in tips]
        source=['tracked' if p else 'unresolved' for p in before]
        for i,p in enumerate(CLOSE_READS.get(key,(None,None))):
            if before[i] is None and p:
                before[i]=p
                source[i]='manual close'
        def point(p):
            return np.mean(p,axis=0).round(1).tolist() if all(v is not None for v in p) else None
        results.append(dict(id=e['id'],contact_pad_uv=tips,contact_center_uv=point(tips),close_pad_uv=before,
                            close_center_uv=point(before),close_origin=source))
        imgs=[]
        for idx,pair in [(j,before),(k,tips)]:
            img=cv2.imread(str(files[idx]))
            img=cv2.LUT(img,np.uint8(255*(np.arange(256)/255.)**.65))
            for p in pair:
                if p is not None:
                    cv2.circle(img,tuple(np.rint(p).astype(int)),3,(0,240,255),1,cv2.LINE_AA)
            center=point(pair)
            if center:
                cv2.drawMarker(img,tuple(np.rint(center).astype(int)),(255,200,20),cv2.MARKER_CROSS,7,1)
            imgs.append(cv2.resize(img[280:393,175:328],None,fx=1.4,fy=1.4))
        strip=cv2.copyMakeBorder(np.hstack(imgs),18,0,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(strip,e['id'][:15],(3,13),0,.4,(255,255,255),1)
        sheets.append(strip)
    assert len(results)==len(TIPS)==18
    for i in range(0,18,6):
        cv2.imwrite(str(out/f'pads{i}.png'),np.vstack([np.hstack(sheets[j:j+2]) for j in range(i,i+6,2)]))
    (out/'pad_uv.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    w,g,t,o=map(Path,sys.argv[1:]);measure(w,read(g),t,o)
