"""Check wrist landmarks and expert reference offsets using private archived frames."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def stats(x):
    return {k:round(float(v),2) for k,v in zip(("min","p10","median","p90","max"),
                np.percentile(x,[0,10,50,90,100]))}


def image_offset(a,b):
    mask=np.zeros_like(a)
    mask[80:450,325:626]=255
    mask[:135,100:500]=255
    orb=cv2.ORB_create(1800,edgeThreshold=12,fastThreshold=8)
    ka,da=orb.detectAndCompute(a,mask);kb,db=orb.detectAndCompute(b,mask)
    matches=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
    permitted=[(ka[x.queryIdx].pt,kb[x.trainIdx].pt) for x,y in matches if x.distance<.78*y.distance]
    p,q=[np.ascontiguousarray(x,dtype=np.float32) for x in np.asarray(permitted).transpose(1,0,2)]
    cv2.setRNGSeed(123)
    M,good=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2)
    if good.sum()<50:
        raise ValueError("Insufficient stationary background matches")
    return float(np.linalg.norm(M@np.array([227,323,1.])-[227,323]))


def wrist(image,measure,fingertip):
    yy,left,right,top=measure
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY); chroma=np.ptp(image,axis=2)
    tips=[fingertip(gray,chroma,0,355,"left"),fingertip(gray,chroma,355,640,"right")]
    if not all(t is not None for t in tips):
        raise ValueError("Both finger landmarks required")
    jaw=np.mean(tips,axis=0)
    result=dict(tips_px=np.round(tips,1).tolist(),width_scan_y=yy,
                wood_top_minus_jaw_y_px=round(top-jaw[1],1) if right is not None else None)
    if right is not None:
        delta=(left+right)/2-jaw[0]
        result.update(lateral_px=round(delta,1),
            lateral_projected_mm=round(delta*35/(right-left),1))
    else:
        result["wood_left_minus_jaw_x_px"]=round(left-jaw[0],1)
    return result


def pad_edge(image,fingertip):
    # For these archived views the upper wooden edge occludes the red paper.
    # Use the right pad as the shared reference. The dark wooden face can join
    # the left-pad component in some low field frames.
    grey=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    right=fingertip(grey,np.ptp(image,axis=2),355,640,"right")
    if right is None: return None
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB)[:,:,1].astype(float)
    heights=[]
    for x in range(351,374,2):
        a=lab[:,x]
        for y in range(255,451):
            if a[y]<=149 and np.median(a[y-10:y-3])>=151 and np.median(a[y+4:y+11])<=144:
                heights.append(y);break
    if len(heights)<6 or np.ptp(heights)>13: return None
    return float(np.median(heights)-right[1])


def track_edge(root,run,fingertip):
    files=sorted(root.glob(run+"_low_*.png"))
    if not files: return None
    gaps=[pad_edge(cv2.imread(str(f)),fingertip) for f in files]
    known=[v for v in gaps if v is not None]
    return dict(images=len(files),resolved=len(known),edge_minus_right_tip_px=stats(known))


def run(work,root,evidence_path):
    sys.path.insert(0,str(work/"piper_test_console_pika_b1_full_v1"))
    from b1_height_vision import fingertip
    d=json.loads(evidence_path.read_bytes())
    marks=json.loads(Path(__file__).with_name("wrist_landmarks.json").read_bytes())
    cohort=[]
    for r in d['episodes']:
        if r['id'].startswith('20261202'):
            key=r['id'][9:15]
            view=cv2.imread(str(root/(r['id']+'_wrist.jpg')))
            reading=wrist(view,marks['expert'][key],fingertip)
            edge=pad_edge(view,fingertip)
            # Require the auto edge to agree with the visually marked wood top.
            edge_known=edge is not None and abs(edge+reading["tips_px"][1][1]-marks["expert"][key][3])<=16
            r.update(wrist=reading,edge_right_tip_px=round(edge,2) if edge_known else None)
            early=cv2.imread(str(root/(r['id']+'_stroke.jpg')))
            early_edge=pad_edge(early,fingertip)
            r['stroke_edge_right_tip_px']=round(early_edge,2) if early_edge is not None else None
            cohort.append(r)
    assert len(cohort)==24
    E=[r['res'] for r in cohort if r['res'] is not None]
    residual=np.asarray(E)
    center=np.median(residual,axis=0)
    loo=[np.linalg.norm(v-np.median(np.delete(residual,i,axis=0),axis=0)) for i,v in enumerate(residual)]
    d['same_day']=dict(n=len(cohort),with_static_wood_anchor=len(E),
        edge_reference_n=sum(r["edge_right_tip_px"] is not None for r in cohort),
        stroke_edge_n=sum(r["stroke_edge_right_tip_px"] is not None for r in cohort),
        stroke_edge_minus_right_tip_px=stats([r['stroke_edge_right_tip_px'] for r in cohort if r['stroke_edge_right_tip_px'] is not None]),
        edge_minus_right_tip_px=stats([r["edge_right_tip_px"] for r in cohort if r["edge_right_tip_px"] is not None]),
        lateral_projected_mm=stats([r['wrist']['lateral_projected_mm'] for r in cohort]),
        wood_top_minus_jaw_y_px=stats([r['wrist']['wood_top_minus_jaw_y_px'] for r in cohort]),
        raw_residual_mm=stats(np.linalg.norm(residual,axis=1)),median_raw_residual_vector_mm=center.tolist(),
        loo_corrected_residual_mm=stats(loo))
    for r in d['field']:
        im=cv2.imread(str(root/(r['run']+'_last.png')))
        r['wrist']=wrist(im[:,640:],marks['field'][r['run']],fingertip)
        r['low_sequence_wrist']=track_edge(root,r['run'],fingertip)
        r["z_above_highest_expert_mm"]=round(max(0.,r['tip_xyz_mm'][2]-d['expert_height']['max']),2)
        r["z_minus_expert_median_mm"]=round(r['tip_xyz_mm'][2]-d['expert_height']['median'],2)
        r['background_registration_to_experts_px']=stats([image_offset(
            cv2.cvtColor(im[:,:640],cv2.COLOR_BGR2GRAY),cv2.imread(str(root/(v['id']+'_overhead.jpg')),0))
            for v in cohort if v['res'] is not None])
        if r.get('raw_xy_residual') is not None:
            r['offset_corrected_planar_distance_mm']=round(float(np.linalg.norm(
                np.asarray(r['raw_xy_residual'])-center)),2)
            r['nearest_same_day_reference_uv_px']=round(min(np.linalg.norm(
                np.array(r['anchor_uv'])-v['uv']) for v in cohort if v['uv'] is not None),2)
    return d


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("work","images","evidence"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(run(args.work,args.images,args.evidence),indent=2,allow_nan=False))
