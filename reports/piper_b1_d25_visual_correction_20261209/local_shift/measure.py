"""Paired held-out D25 wrist interventions on the segmented wooden block."""
import collections
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

SHIFTS=(-12,-8,-4,0,4,8,12)
KERNEL=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))


def shape_mask(rgb):
    """Return a single convex wood silhouette with safe horizontal destination space."""
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    seed=cv2.inRange(hsv,(6,37,42),(32,240,235))
    seed[:16]=0
    seed[:,:19]=0
    seed[:,173:]=0
    count,labels,stats,centers=cv2.connectedComponentsWithStats(seed)
    choices=[]
    for j in range(1,count):
        x,y,w,h,area=stats[j]
        if 17<=w<=51 and 18<=h<=54 and area>=305 and area>=.51*w*h and x>20 and y>16 and x+w<172 and y+h<143:
            choices.append(j)
    if len(choices)!=1:return None
    j=choices[0]
    x,y,w,h,a=stats[j].tolist()
    # The hue seed has high precision on the top face. GrabCut recovers its darker side.
    zone=np.zeros(seed.shape,np.uint8)
    zone[max(0,y-4):y+h+8,max(0,x-4):x+w+5]=cv2.GC_PR_BGD
    seed_only=(labels==j).astype(np.uint8)
    zone[cv2.dilate(seed_only,KERNEL,iterations=2)>0]=cv2.GC_PR_FGD
    zone[cv2.erode(seed_only,KERNEL,iterations=2)>0]=cv2.GC_FGD
    cv2.setRNGSeed(410)
    cv2.grabCut(rgb,zone,None,np.zeros((1,65)),np.zeros((1,65)),2,cv2.GC_INIT_WITH_MASK)
    fg=np.uint8((zone==cv2.GC_FGD)|(zone==cv2.GC_PR_FGD))
    contours,_=cv2.findContours(fg,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    contour=max(contours,key=cv2.contourArea)
    mask=np.zeros_like(seed)
    cv2.fillConvexPoly(mask,cv2.convexHull(contour),255)
    xx,yy,ww,hh=cv2.boundingRect(mask)
    area=cv2.countNonZero(mask)
    if yy<14 or yy+hh>142 or not .7*a<=area<=1.8*a or ww>w+10 or hh>h+12:return None
    # Preserve fingers, plate edges and the image boundary at every proposed shift.
    expanded=cv2.dilate(mask,KERNEL)
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    forbidden=(gray<48)|((hsv[:,:,0]>78)&(hsv[:,:,1]>52))
    union=np.zeros_like(mask,dtype=bool)
    for dx in SHIFTS:union |= np.roll(expanded,dx,axis=1)>0
    exterior=union & (mask==0)
    if np.any(forbidden & exterior):return None
    return mask


def rgb_edit(rgb, mask, delta, method):
    b=cv2.inpaint(rgb,mask,3,method)
    source=mask>0
    target=np.roll(source,delta,axis=1)
    b[target]=np.roll(rgb,delta,axis=1)[target]
    assert np.array_equal(b[~(source|target)],rgb[~(source|target)])
    return b


def stats(values):
    v=np.array(values,float)
    if not len(v):return {'n':0}
    return dict(n=len(v),toward_gt1=int((v>1).sum()),away_gt1=int((v<-1).sum()),within_1=int((abs(v)<=1).sum()),
                same_sign=int((v>0).sum()),median_mm=round(float(np.median(v)),4),
                p25_mm=round(float(np.percentile(v,25)),4),p75_mm=round(float(np.percentile(v,75)),4))


def summary(rows,key):
    out={}
    for d in (4,8,12):
        left=np.array([r[key][str(-d)] for r in rows])
        right=np.array([r[key][str(d)] for r in rows])
        out[str(d)]={'left':stats(left),'right':stats(right),'paired':stats((left+right)/2),
                     'both_toward_gt1':int(((right>1)&(left>1)).sum())}
    ordered=np.array([[-r[key][str(d)] if d<0 else r[key][str(d)] for d in SHIFTS] for r in rows])
    delta=np.diff(ordered,axis=1)
    out['all_steps_nondecreasing']=int((delta>=-.0001).all(axis=1).sum())
    out['all_steps_tolerate_1mm']=int((delta>=-1).all(axis=1).sum())
    return out


def main(project,station,out):
    run=project/'offline_diagnostics/b1_d_train50_20261209'
    sys.path.insert(0,str(run/'code'))
    import b1eval as ev, b1train as bt
    from collections import Counter
    bt.initialize(project/'offline_diagnostics/i1_ode_v3_bc_20261207',project/'offline_diagnostics/i1_train50_ode_eef_abcd_20261208')
    from evaluate_v3 import wrist_left
    cv2.setNumThreads(1)
    camera_file=station/'wrist_camera.json'
    camera=ev.read(camera_file)
    locked=ev.read(run/'evaluation/selection.json')
    weight=run/'D/ema_025.pt'
    assert ev.digest(weight)==locked['weight'] and ev.digest(camera_file)==locked['camera_sha256']
    ds=bt.Dataset(run/'cache')
    m=bt.load_ema(ds,weight,ev.read(run/'preflight.json'));m.eval()
    c=ev.Cache(run/'cache')
    windows=[];qc=[];panels=[];details=[]
    for e in c.episodes('test'):
        info=e['ep'];lo,hi=info['start'],info['stop'];rank=info['reverse_rank']
        close=ev.events(c.command[lo:hi,6],c.gripper_valid[lo:hi],c.gap_after[lo:hi],3)['close']
        masks={}; bases=[i for i in e['bases'] if i>=lo+7 and i+7<=lo+close and np.min(c.state[i-7:i+1,6])>=60]
        for i in sorted({k for b in bases for k in range(b-7,b+1)}):
            masks[i]=shape_mask(np.ascontiguousarray(c.images[i,1].transpose(1,2,0)))
        eligible=[]
        for i in bases:
            history=[masks[k] for k in range(i-7,i+1)]
            if any(v is None for v in history):continue
            centroids=np.array([np.argwhere(v).mean(axis=0) for v in history])
            ar=np.array([np.count_nonzero(v) for v in history])
            if np.max(np.linalg.norm(np.diff(centroids,axis=0),axis=1))>5 or np.max(np.abs(np.diff(np.log(ar))))>.3:continue
            eligible.append(i)
        picked=[]
        for i in eligible:
            if not picked or i>=picked[-1]+8:picked.append(i)
        if len(picked)>5:picked=[picked[j] for j in np.linspace(0,len(picked)-1,5).round().astype(int)]
        qc.append(dict(rank=rank,group=info['group'],preclosure_gripper_open_bases=len(bases),valid_contours=len(eligible),selected=[int(i-lo) for i in picked]))
        for i in picked:
            h,q,prev=ev.vectors(c,e,[i]);orig=h[0]
            axis=wrist_left(q[0,:6].astype(float),camera)
            rgb=[np.ascontiguousarray(img[1].transpose(1,2,0)) for img in orig]
            mk=[masks[k] for k in range(i-7,i+1)]
            variants=[orig];names=[('original',0)];pixel_qc=[]
            for name,method in [('telea',cv2.INPAINT_TELEA),('ns',cv2.INPAINT_NS)]:
                for dx in SHIFTS:
                    v=orig.copy()
                    for n in range(8):
                        edit=rgb_edit(rgb[n],mk[n],dx,method)
                        v[n,1]=edit.transpose(2,0,1)
                    if dx==0:assert np.array_equal(v,orig)
                    assert np.array_equal(v[:,0],orig[:,0])
                    variants.append(v);names.append((name,dx))
                    pixel_qc.append(int(np.any(v[:,1]!=orig[:,1],axis=1).sum()))
            with torch.inference_mode():
                xyz,_,_=bt.E.predict(m,'D',np.ascontiguousarray(variants),np.repeat(q,len(variants),axis=0),np.repeat(prev,len(variants),axis=0))
            end=np.asarray(xyz)[:,-1]
            diff=end-end[0]
            scores={'telea':{},'ns':{}}
            row=dict(rank=rank,group=info['group'],local_base=int(i-lo),max_edit_fraction=round(max(pixel_qc)/(8*144*192),5))
            for j,(name,dx) in enumerate(names[1:],1):
                # wrist_left gives the robot-plane movement corresponding to left in the image.
                scores[name][str(dx)]=round(float(diff[j,:2]@axis)*(-np.sign(dx)),6) if dx else 0.
                if dx==0:row[name+'_zero_xyz_diff_mm']=round(float(np.linalg.norm(diff[j])),7)
            row.update(scores)
            windows.append(row)
            if len(panels)<100:
                preview=[]
                for j in (0,1,7):
                    im=np.ascontiguousarray(variants[j][-1,1].transpose(1,2,0)[:,:,::-1]);preview.append(im)
                contours,_=cv2.findContours(mk[-1],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(preview[0],contours,-1,(40,255,20),1)
                cv2.putText(preview[0],f'{rank}:{i-lo}',(2,12),0,.4,(0,255,255),1)
                panels.append(np.hstack(preview))
        print(rank,len(bases),len(eligible),len(picked),flush=True)
    if not windows:raise ValueError('No eligible windows')
    for start in range(0,len(panels),12):cv2.imwrite(str(out/f'private_qc_{start//12}.jpg'),np.vstack(panels[start:start+12]))
    case_means=[]
    for rank in sorted({r['rank'] for r in windows}):
        group=[r for r in windows if r['rank']==rank]
        case_means.append(dict(rank=rank,n=len(group),telea={str(k):float(np.median([r['telea'][str(k)] for r in group])) for k in SHIFTS}))
    output=dict(weight=locked['weight'],camera_sha256=ev.digest(camera_file),rank_counts=qc,n_windows=len(windows),episodes=len(case_means),
                telea=summary(windows,'telea'),second_inpaint_ns=summary(windows,'ns'),
                equal_episode_median=summary(case_means,'telea'),by_episode=case_means,
                edit_fraction_max=max(r['max_edit_fraction'] for r in windows),
                zero_repaste_max_xyz_mm=max(max(r['telea_zero_xyz_diff_mm'],r['ns_zero_xyz_diff_mm']) for r in windows),
                within_method_median_abs_disagreement_mm=float(np.median([abs(r['telea'][str(k)]-r['ns'][str(k)]) for r in windows for k in SHIFTS if k])),
                per_window=windows)
    (out/'local_shift_results.json').write_text(json.dumps(output,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8')
    print('done',len(windows),len(case_means),flush=True)

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
