"""Measure tool descent and visible wood edge versus the two dark finger tips."""
import json
from pathlib import Path
import sys
from collections import Counter

import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
PRIVATE=Path(sys.argv[8])
MEMORY=Path(sys.argv[9])
RELATIVE=Path(sys.argv[10])
sys.path[:0]=[str(PRIVATE),str(MEMORY)]
from train import archived_inputs,read,sha
from replay_wrist import pure_functions


def save(name,v):
    (HERE/name).write_text(json.dumps(v,allow_nan=False,indent=2)+"\n")


def fingertip(gray,chroma,start,end,side):
    view=gray[265:,start:end]
    if view.size==0:
        return None
    colored=chroma[265:,start:end]
    mask=((view<44)&(colored<=29)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    candidates=[]
    for k in range(1,count):
        x,y,w,h,area=stats[k]
        if area<1200 or h<32 or w<24:
            continue
        exterior=x<=4 if side=="left" else x+w>=view.shape[1]-4
        if not exterior:
            continue
        candidates.append((area,k))
    if not candidates:
        return None
    y,x=np.where(labels==max(candidates)[1])
    outer=np.percentile(x,98 if side=="left" else 2)
    end_mask=abs(x-outer)<=6
    if end_mask.sum()<20:
        return None
    yy=float(np.percentile(y[end_mask],12)+265)
    if not 285<=yy<=462:
        return None
    return [float(outer+start),yy]


def observe(im,support,face,edge,boxer,stock):
    box=support
    source="stock_fallback"
    if box is None:
        box=face(im)
        source="visible_outline"
    if box is None:
        direct=stock(im)
        if direct is not None:
            box=boxer(edge(im),direct)
    if box is None:
        return None
    x,y,w,h=map(float,box)
    if not 70<=w<=216 or not 250<=y<=405 or abs(x+w/2-355)>100:
        return None
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    chroma=np.ptp(im,axis=2)
    left=fingertip(gray,chroma,0,min(307,round(x-8)),"left")
    right=fingertip(gray,chroma,max(396,round(x+w+8)),640,"right")
    if left is None or right is None:
        return None
    midpoint=(left[1]+right[1])/2.
    return dict(wood_top_px=y,wood_center_x_px=x+w/2.,wood_width_px=w,tip_mean_y_px=midpoint,
                offset_px=y-midpoint,normalized_offset=(y-midpoint)/w,
                left=left,right=right,box=[x,y,w,h],source=source)


def board(im,dat,note):
    if dat is not None:
        xy=(int(dat["wood_center_x_px"]),int(dat["wood_top_px"]))
        cv2.circle(im,xy,5,(255,255,20),-1)
        for point in (dat["left"],dat["right"]):
            cv2.circle(im,tuple(round(x) for x in point),5,(10,255,255),-1)
    out=cv2.resize(im,(288,216),interpolation=cv2.INTER_AREA)
    cv2.putText(out,note,(4,16),cv2.FONT_HERSHEY_SIMPLEX,.43,(0,0,0),2,cv2.LINE_AA)
    cv2.putText(out,note,(4,16),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
    return out


def main():
    cv2.setNumThreads(1)
    ip=archived_inputs()
    from b1_alignment_gate import wrist_block
    prior=read(MEMORY/"outcomes.json")
    guards=prior["identity"]["guard"]
    assert all(sha(ip.live/f)==v for f,v in guards.items())
    trace=read(RELATIVE/"frames_private.json")["archive"]
    collected={}
    temporal=Path(sys.argv[4])/"temporal.py"
    lines=Path(sys.argv[5])/"wrist_lines.py"
    assert sha(temporal)==prior["edge_inputs"]["temporal"] and sha(lines)==prior["edge_inputs"]["wrist_lines"]
    ed,box=pure_functions(temporal,("edge_data","supported_box"))
    face=pure_functions(lines,("segments","face_candidates","outline_candidates","visible_face"))[-1]
    for ep,rec in ip.subjects("archive"):
        scored=prior["cases"]["archive"][ep]
        if ep not in prior["review_archive_ids"] or scored["new_frame"] is None:
            continue
        p=scored["new_frame"]
        t=scored["anchor"]
        frames=[r for r in trace[ep] if p-15<=r["frame"]<=max(p+8,t+8)]
        assert frames
        annotated=[]
        path=[]
        for r in frames:
            i=r["frame"]
            im=ip.rp.imaging(rec,i,"wrist")
            obs=observe(im,r.get("support"),face,ed,box,wrist_block)
            if i in {p-8,p-4,p-2,p,p+8,t-8,t,t+5}:
                annotated.append(board(im,obs,f"{ep[9:15]} frame {i} exp {i-t:+d}"))
            path.append(dict(frame=i,stamp=r["stamp"],z_mm=r["z_mm"],expert_rel_mm=r["expert_relative_mm"],
                             wrist=r["wrist"],supplement=r["supplement"],new_over=r["new_over"],intent=r["intent"],
                             obs=obs))
        while len(annotated)%3:
            annotated.append(np.zeros_like(annotated[0]))
        panels=[np.hstack(annotated[i:i+3]) for i in range(0,len(annotated),3)]
        assert cv2.imwrite(str(HERE/f"markers_{ep[9:15]}.jpg"),np.vstack(panels))
        collected[ep]=dict(expert=t,trigger=p,case=scored["new_type"],rows=path)
        print(ep,len(path),sum(r["obs"] is not None for r in path),flush=True)
    assert len(collected)==6
    save("clips_private.json",dict(cases=collected,identity=prior["identity"],prior_sha=sha(MEMORY/"outcomes.json")))
    print("CLIP_MEASURES_COMPLETE",flush=True)


if __name__=="__main__":
    main()
