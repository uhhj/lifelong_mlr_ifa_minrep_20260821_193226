"""Training-only pixel/ROI check; held-out placements and robot images are not read."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from native_cache import episode_paths, read
from native_view import ROI, SIZE, CROP


def component(img,x,y,blank):
    x,y=int(round(x)),int(round(y))
    vals=img.astype(np.float32)/blank.clip(20)
    b,g,r=vals.transpose(2,0,1)
    mask=(r-g>.020)&(r-g<.28)&(g-b>.065)&(g-b<.255)&(g>.40)&(g<1.16)
    mask=cv2.morphologyEx(np.uint8(mask),cv2.MORPH_OPEN,np.ones((2,2),'u1'))
    _,labels,stats,centres=cv2.connectedComponentsWithStats(mask,connectivity=8)
    candidates=[]
    for i,(a,z,w,h,n) in enumerate(stats[1:],1):
        if not (a<=x<a+w and z<=y<z+h and n>.5*w*h):continue
        if a==0 or z==0 or a+w==img.shape[1] or z+h==img.shape[0]:continue
        candidates.append((np.linalg.norm(centres[i]-[x,y]),w,h))
    if not candidates:return None
    return min(candidates)[1:]


def main(work,dest):
    base=work/'offline_diagnostics/b1_spatial74_20261202'
    ref=base/'ode_cache'
    lab=np.load(base/'supervision.npz')
    uv=(lab['overhead_uv']+.5)*5-np.array([.5,80.5])
    valid=lab['overhead_valid']
    cropx=ROI[0]+(SIZE[0]-CROP[0])*2
    cropy=ROI[1]+(SIZE[1]-CROP[1])*2
    usable=(uv[:,:,0]>=cropx)&(uv[:,:,0]<ROI[2]-(cropx-ROI[0]))&(uv[:,:,1]>=cropy)&(uv[:,:,1]<ROI[3]-(cropy-ROI[1]))
    cache=np.load(dest/'ode_cache/head_camera.npy',mmap_mode='r')
    stamps=np.load(ref/'stamps_ns.npy',mmap_mode='r')
    rows=[]
    per_ep=[]
    for ep in read(ref/'metadata.json')['episodes']:
        lo,hi=ep['start'],ep['stop']
        inds=np.flatnonzero(valid[lo:hi,0])
        if not len(inds):continue
        selected=inds[np.unique(np.rint(np.linspace(0,len(inds)-1,min(5,len(inds)))).astype(int))]
        paths=episode_paths(work,ep,stamps[lo:hi])
        group=[]
        for j in selected:
            raw=cv2.imread(str(paths[j]))
            x,y=np.rint(uv[lo+j,0]).astype(int)
            white=np.median(raw[290:430:6,555:625:6],axis=(0,1))
            native=component(raw[y-40:y+41,x-40:x+41],40,40,white)
            if native is None:continue
            # Actual overhead network pixels before RGB normalization; deterministic center crop.
            native_image=cache[lo+j].transpose(1,2,0)[:,:,::-1][8:-8,8:-8]
            hx,hy=np.rint((np.array([x-ROI[0],y-ROI[1]])+.5)/2-.5-8).astype(int)
            input_box=component(native_image[hy-21:hy+22,hx-21:hx+22],21,21,white)
            if input_box is None:continue
            group.append([*map(int,native),*map(int,input_box)])
        if group:
            rows.extend(group)
            per_ep.append(np.median(group,axis=0))
    assert len(per_ep)>20 and min(np.sum(valid,axis=0))>0
    def summary(values):
        return np.round(np.percentile(values,[10,50,90],axis=0),3).tolist()
    r=dict(roi=ROI,cache_size=SIZE,crop_size=CROP,all_training_episodes=74,
           detected_episodes=len(per_ep),scored_frames=len(rows),quantiles=[10,50,90],
           dimensions=['native_width','native_height','actual_input_width','actual_input_height'],
           frames_p10_p50_p90=summary(rows),episode_median_p10_p50_p90=summary(per_ep),
           labelled_points_per_role=valid.sum(axis=0).tolist(),
           labelled_points_inside_all_training_crops=(valid&usable).sum(axis=0).tolist())
    for group,values in [('frames',rows),('episode_medians',per_ep)]:
        actual=np.asarray(values)[:,2:4]
        keep=(actual>=16)&(actual<=24)
        r[group+'_within_16_to_24_px']=dict(total=len(actual),width=int(keep[:,0].sum()),
                                            height=int(keep[:,1].sum()),both=int(keep.all(axis=1).sum()))
    print(r,flush=True)
    (dest/'pretrain_pixels.json').write_text(json.dumps(r,indent=2)+'\n')
    assert np.array_equal((valid&usable).sum(0),valid.sum(0))
    assert all(16<=v<=24 for v in np.median(per_ep,axis=0)[2:]),'Insufficient training-image block support'


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(__file__).resolve().parent)
