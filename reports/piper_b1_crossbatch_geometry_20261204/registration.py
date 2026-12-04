"""Measure cross-batch image registration and build private native-pixel inspection sheets."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from geometry import data, read

MARKS = {'desk_hole': (504,175), 'red_paper_corner': (313,393), 'red_upper_corner': (323,308),
         'blue_tray_upper_left': (54,173), 'blue_tray_upper_right': (180,180), 'purple_upper_right': (490,360)}
NOV = '20261123_222344_1410381'
DEC = '20261202_163019_3201875'


def locate(first, second, x, y, radius=78, patch=13):
    h,w = second.shape
    x0,y0 = max(0,x-patch-radius), max(0,y-patch-radius)
    x1,y1 = min(w,x+patch+radius+1), min(h,y+patch+radius+1)
    template = first[y-patch:y+patch+1,x-patch:x+patch+1]
    scores = cv2.matchTemplate(second[y0:y1,x0:x1], template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (i,j) = cv2.minMaxLoc(scores)
    return x0+i+patch, y0+j+patch, score


def compare(first, second):
    # Track the upper blue rim along fixed, unobstructed image columns.
    def rim(im,u):
        strip=im[155:195,u-1:u+2].astype(float).mean(axis=1)
        chroma=strip[:,0]-strip[:,2]
        gradient=chroma[4:]-chroma[:-4]
        pos=int(np.argmax(gradient))
        return pos+157, float(gradient[pos])
    rim_result={}
    for u in (72,93,116):
        v1,s1=rim(first,u)
        v2,s2=rim(second,u)
        rim_result['blue_upper_u'+str(u)] = dict(reference=[u,v1],match=[u,v2],delta=[0,v2-v1],
               score=round(min(s1,s2),3),valid=min(s1,s2)>=15)
    first, second = [cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in (first,second)]
    result = {}
    for name,(x,y) in MARKS.items():
        u,v,score = locate(first,second,x,y)
        bx,by,back = locate(second,first,u,v)
        valid = min(score,back) >= .82 and np.hypot(x-bx,y-by) <= 2
        result[name] = dict(reference=[x,y],match=[u,v],delta=[u-x,v-y],score=round(score,4),valid=bool(valid))
    return dict(**result,**rim_result)


def run(work,geo,trial,out):
    eps, labels, stamps, _, _, _, paths = data(work,geo,trial)
    all_start = {}
    sheets = []
    for ep in eps:
        eid = ep['id']
        files = paths(work,ep,stamps[ep['start']:ep['stop']])
        all_start[eid] = cv2.imread(str(files[0]))
        if np.linalg.norm(np.array(labels[eid]['uv'])-[247,342]) > 10:
            continue
        event=sys.argv[5] if len(sys.argv)>5 else 'contact'
        native = cv2.imread(str(files[labels[eid][event+'_index']]))
        crop = native[300:395,192:307]
        bright=cv2.LUT(crop,np.uint8(255*(np.arange(256)/255.)**.55))
        tile = cv2.resize(bright, None, fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
        tile = cv2.copyMakeBorder(tile,26,0,0,0,cv2.BORDER_CONSTANT)
        cv2.putText(tile,eid[4:15],(3,12),0,.45,(255,255,255),1)
        for u in range(200,301,10):
            x=2*(u-192)
            cv2.line(tile,(x,22),(x,29),(80,240,240),1)
            cv2.putText(tile,str(u),(x-8,21),0,.26,(200,220,255),1)
        for v in range(310,391,10):
            y=26+2*(v-300)
            cv2.line(tile,(0,y),(5,y),(80,240,240),1)
            cv2.putText(tile,str(v),(2,y),0,.27,(240,255,255),1)
        sheets.append(tile)
    cv2.imwrite(str(out/f'pixel_{event}.png'),np.vstack([np.hstack(sheets[i:i+3]) for i in range(0,len(sheets),3)]))
    field=next(row for row in map(json.loads,(trial/'inputs.jsonl').open()) if row['mode_at_query']=='execute')
    field_image=cv2.imread(str(trial/field['images']['scene']))[:,:640]
    result={'named_pair':compare(all_start[NOV],all_start[DEC]),'dec_to_field':compare(all_start[DEC],field_image)}
    for name,reference,others in [('Nov_to_allNov',NOV,'20261123'),('Nov_to_allDec',NOV,'20261202')]:
        values = [compare(all_start[reference],im) for eid,im in all_start.items() if eid.startswith(others)]
        result[name]={}
        for mark in values[0]:
            ok=[v[mark]['delta'] for v in values if v[mark]['valid']]
            result[name][mark]=dict(n=len(ok),median=np.median(ok,axis=0).tolist() if ok else None,
                p90=float(np.percentile(np.linalg.norm(ok,axis=1),90)) if ok else None)
    (out/'registration.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    work, geometry, trial, out=map(Path,sys.argv[1:5])
    run(work,read(geometry),trial,out)
