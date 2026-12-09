"""Perturb the block alone in the overhead camera of retained B1 test observations."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch

def read(path):
    return json.loads(path.read_bytes())

def estimate(x,y):
    design=np.column_stack((x,np.ones(len(x))))
    weights=np.ones(len(x))
    for _ in range(8):
        w=weights[:,None]**.5
        beta=np.linalg.lstsq(w*design,w*y,rcond=None)[0]
        residual=np.linalg.norm(design@beta-y,axis=1)
        weights=np.minimum(1,np.maximum(1,1.5*np.median(residual))/np.maximum(residual,.01))
    return beta

def contour(rgb,expected):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    region=cv2.inRange(hsv,(5,30,48),(35,185,230))
    choices=[]
    for boundary in cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(boundary)
        cent=np.array([x+(w-1)/2,y+(h-1)/2])
        if np.linalg.norm(cent-expected)>4 or not 4<=w<=18 or not 4<=h<=18:continue
        hull=cv2.convexHull(boundary)
        if cv2.contourArea(hull)<max(10,.44*w*h):continue
        mask=np.zeros_like(region)
        cv2.fillConvexPoly(mask,hull,255)
        mask=cv2.dilate(mask,np.ones((3,3),np.uint8))
        choices.append((mask,cent))
    return choices[0] if len(choices)==1 else None

def shift(rgb,mask,dx,dy):
    empty=cv2.inpaint(rgb,mask,2,cv2.INPAINT_TELEA)
    target=np.roll(mask,(dy,dx),(0,1))>0
    empty[target]=np.roll(rgb,(dy,dx),(0,1))[target]
    return empty

def main(run,station,out):
    sys.path[:0]=[str(station),str(run/'code')]
    import b1eval as ev
    import b1train as train
    from b1_d25_policy import load
    from catalog import catalog
    train.initialize(run.parent/'i1_ode_v3_bc_20261207',run.parent/'i1_train50_ode_eef_abcd_20261208')
    profile=catalog()['B1-Train50-D25-20261209']
    model,_,_=load(profile,torch.device('cuda'),station.parent)
    cache=ev.Cache(run/'cache')
    choice=read(run/'cache/selection.json')['splits']
    coords={r['id']:np.array(r['start_xy_px'])*.6 for rows in choice.values() for r in rows}
    pixels=[];closure=[]
    for e in cache.meta['episodes']:
        if e['split']!='train':continue
        cut=slice(e['start'],e['stop'])
        close=ev.events(cache.command[cut,6],cache.gripper_valid[cut].astype(bool),cache.gap_after[cut].astype(bool),3)['close']
        if close is None:continue
        pixels.append(coords[e['episode_id']])
        closure.append(train.E.G.fk(cache.command[e['start']+close,:6].astype(float))[0][:2])
    x,y=np.array(pixels),np.array(closure)
    beta=estimate(x,y)
    loo=[];constant=[]
    for i in range(len(x)):
        other=np.arange(len(x))!=i
        loo.append(np.linalg.norm(np.r_[x[i],1.]@estimate(x[other],y[other])-y[i]))
        constant.append(np.linalg.norm(np.median(y[other],axis=0)-y[i]))
    rows=[];eligible=0;checks={}
    cv2.setNumThreads(1)
    variants=[(0,0),(-6,0),(-3,0),(3,0),(6,0),(0,-6),(0,-3),(0,3),(0,6)]
    for e in cache.episodes('test'):
        item=e['ep'];base=item['start'];center=coords[item['episode_id']]
        cut=slice(base,item['stop'])
        end=ev.events(cache.command[cut,6],cache.gripper_valid[cut].astype(bool),cache.gap_after[cut].astype(bool),3)['close']
        if end is None:continue
        for t in (0,8,16,24,32):
            i=base+t
            if i not in e['bases'] or t+7>=end:continue
            eligible+=1
            hist=cache.history(e,i)
            rgb=np.ascontiguousarray(hist[:,0].transpose(0,2,3,1))
            sensed=[contour(im,center) for im in rgb]
            if any(s is None for s in sensed):continue
            if np.max(np.ptp(np.array([s[1] for s in sensed]),axis=0))>2:continue
            safe=True
            for im,(mask,_) in zip(rgb,sensed):
                for dx,dy in variants[1:]:
                    new=(np.roll(mask,(dy,dx),(0,1))>0)&(mask==0)
                    if np.any(new) and np.mean(np.max(im[new],axis=1)<70)>.10:safe=False
            if not safe:continue
            images=[hist]
            for dx,dy in variants:
                h=hist.copy()
                h[:,0]=np.stack([shift(im,s[0],dx,dy).transpose(2,0,1) for im,s in zip(rgb,sensed)])
                images.append(h)
            assert np.array_equal(images[0],images[1])
            if item['reverse_rank'] not in checks:
                x0,y0=np.rint(center).astype(int)
                triplet=[]
                for j in (2,0,5):
                    crop=images[j][-1,0,:,y0-14:y0+15,x0-20:x0+21].transpose(1,2,0).copy()
                    triplet.append(cv2.resize(crop,(164,116),interpolation=cv2.INTER_NEAREST)[:,:,::-1])
                checks[item['reverse_rank']]=np.hstack(triplet)
            q=np.repeat(cache.state[i:i+1],len(images),axis=0)
            pts=train.E.predict(model,'D',np.stack(images),q,q)[0][:,-1,:2]
            sham=float(np.linalg.norm(pts[0]-pts[1]))
            row=dict(rank=item['reverse_rank'],group=item['group'],t=t,sham_mm=sham,axes={})
            for j,axis in enumerate(('image_x','image_y')):
                unit=beta[j]/np.linalg.norm(beta[j])
                proj=(pts[2+4*j:6+4*j]-pts[1])@unit
                target_delta=pts[2+4*j:6+4*j]-pts[1]
                row['axes'][axis]=dict(signed_displacement_for_minus6_minus3_plus3_plus6=proj.tolist(),
                    horizontal_movement_norm_mm=np.linalg.norm(target_delta,axis=1).tolist(),
                    half_difference_3px=float((proj[2]-proj[1])/2),half_difference_6px=float((proj[3]-proj[0])/2))
            rows.append(row)
    result=dict(weight=profile['sha256'],calibration_train=len(x),xy_base_mm_per_input_pixel=beta[:2].tolist(),
                leave_one_out_median_mm=float(np.median(loo)),constant_median_mm=float(np.median(constant)),
                eligible=eligible,windows=len(rows),episodes=len({r['rank'] for r in rows}),rows=rows)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=1)+'\n')
    if checks:
        cv2.imwrite(str(out.parent/'private_overhead_qc.jpg'),np.vstack(list(checks.values())))

if __name__=='__main__':main(*map(Path,sys.argv[1:4]))
