"""Compose a photographed pair of gripper fingers into a recorded wrist view at model resolution."""
import cv2
import numpy as np


SIZE=(144,192)
# Coordinates are at the 192 x 144 model input. Traced inside the two fingers of the 14.5 mm donor.
LEFT=[(0,140),(12,136),(28,132),(40,129),(54,125),(67,121),(74,118),(80,115),(84,111),(87,108),(98,108),(99,112),(99,124),(98,143),(0,143)]
RIGHT=[(116,108),(128,108),(133,110),(139,114),(150,117),(164,120),(179,124),(191,127),(191,143),(117,143),(116,134),(116,119)]
# Points on the visible upper attachment, elbow, lower shaft and lower attachment, for the last frame of each window.
# Numbers follow the wrist coordinate system (x right, y down).
HANDLE={
"185124":[(102,94,121,100,117,100,129),(106,90,126,97,123,106,129),(107,90,129,97,127,108,128),(103,89,124,95,126,105,126),(102,90,124,98,126,104,130),(101,89,121,96,124,103,130)],
"185250":[(90,112,105,118,103,90,147),(90,115,106,123,106,92,154),(92,116,107,122,106,94,155),(92,119,108,126,108,94,155),(92,119,108,126,109,95,154),(93,119,110,126,111,95,153),(93,118,110,125,111,96,154),(95,116,112,124,114,97,154),(96,116,115,125,116,99,155),(98,112,117,122,119,101,152),(101,110,120,118,122,104,148),(103,110,122,119,125,105,146)],
"185443":[(84,106,99,114,95,82,143),(88,107,105,116,101,85,143),(93,106,109,114,105,90,143),(95,106,112,115,110,92,143),(98,107,116,114,113,95,142),(102,105,120,113,120,101,142),(103,104,121,113,122,103,140),(103,102,122,111,124,104,139)]}
# Open finger silhouettes in the field calibration frame. The pose is refined per frame below.
LP=[(0,130),(12,127),(25,124),(37,121),(48,118),(57,115),(62,113),(68,112),(75,113),(77,114),(77,122),(76,133),(74,143),(0,143)]
RP=[(136,114),(140,113),(149,113),(157,115),(166,118),(177,120),(191,123),(191,143),(144,143),(139,133),(136,125)]


def poly(points):
    m=np.zeros(SIZE,np.uint8)
    cv2.fillPoly(m,[np.rint(points).astype(np.int32)],255)
    return m


def erode(mask,r=1):
    return cv2.erode(mask,np.ones((2*r+1,2*r+1),np.uint8))


def wrist_template(reference, current, x,y, side, width):
    # Match the tip appearance within a search box constrained by the observed aperture.
    gray=lambda z:cv2.cvtColor(z,cv2.COLOR_RGB2GRAY)
    a,b=gray(reference),gray(current)
    dx=int(round((60-width)*(.43 if side=="L" else -.48)))
    dy=int(round((width-60)*.12))
    xa,xb=(-15,1) if side=="L" else (1,18)
    ya,yb=-2,14
    lx,ly=x+dx+xa-7,y+dy+ya-6
    hx,hy=x+dx+xb+8,y+dy+yb+7
    patch=a[y+ya:y+yb,x+xa:x+xb]
    score=cv2.matchTemplate(b[ly:hy,lx:hx],patch,cv2.TM_CCOEFF_NORMED)
    _,ncc,_,pos=cv2.minMaxLoc(score)
    return lx+pos[0]-xa-x,ly+pos[1]-ya-y,ncc


def refine_top(frame,mask,side):
    # Follow the source finger/background boundary locally, favoring continuous color edges.
    im=cv2.GaussianBlur(frame.astype(np.float32),(3,3),.6)
    colorgrad=np.linalg.norm(im[2:]-im[:-2],axis=2)
    ys,xs=np.where(mask!=0)
    seq=np.arange(0,xs.max()-1) if side=="L" else np.arange(191,xs.min()+1,-1)
    first=np.array([np.flatnonzero(mask[:,x])[0] for x in seq])
    offsets=np.arange(-5,6)
    candidates=np.clip(first[:,None]+offsets,96,143)
    costs=np.empty((len(seq),len(offsets)))
    paths=np.zeros_like(costs,dtype=int)
    for j,x in enumerate(seq):
        edges=np.minimum(90.,colorgrad[np.clip(candidates[j]-1,0,141),x])
        data=-edges+3.2*abs(offsets)
        if j==0:costs[j]=data
        else:
            transition=costs[j-1,:,None]+6.*abs(offsets[:,None]-offsets[None,:])
            choices=np.argmin(transition,axis=0)
            paths[j]=choices
            costs[j]=data+transition[choices,np.arange(len(offsets))]
    path=int(costs[-1].argmin())
    for j in range(len(seq)-1,-1,-1):
        x=seq[j]; y=candidates[j,path]
        original=np.flatnonzero(mask[:,x])
        mask[:original[-1]+1,x]=0
        mask[y:original[-1]+1,x]=255
        path=paths[j,path]
    return mask


def field_masks(reference,frame,width):
    masks=[]
    for pts,x,y,side in [(LP,77,114,"L"),(RP,136,114,"R")]:
        dx,dy,_=wrist_template(reference,frame,x,y,side,width)
        xy=np.asarray(pts,dtype=float)
        weight=np.clip((xy[:,0]/65 if side=="L" else (191-xy[:,0])/42),0,1)
        xy[:,0]+=dx*weight
        xy[:,1]+=dy*weight
        xy[np.asarray(pts)[:,1]==143,1]=143
        mask=poly(xy)
        mask=refine_top(frame,mask,side)
        masks.append(mask)
    return masks


def protect_handle(anchor,frame,manual,margin=0,return_placement=False):
    x,y,xe,ye,xb,xlow,ylow=manual
    # Registration uses the mount and drawer face, and omits the fingers.
    xa=max(0,x-17);xbx=min(192,x+12);ya=max(0,y-20);yb=y+4
    template=anchor[ya:yb,xa:xbx]
    x1=max(0,xa-13);x2=min(192,xbx+13);y1=max(0,ya-15);y2=min(144,yb+15)
    score=cv2.matchTemplate(frame[y1:y2,x1:x2],template,cv2.TM_CCOEFF_NORMED)
    _,_,_,pos=cv2.minMaxLoc(score)
    dx,dy=x1+pos[0]-xa,y1+pos[1]-ya
    mask=np.zeros(SIZE,np.uint8)
    def point(xx,yy):return int(xx+dx),int(yy+dy)
    cv2.ellipse(mask,point(x,y-3),(7+margin,12+margin),0,0,360,255,-1)
    path=[point(x,y),point(xe-5,ye-5),point(xe,ye),point(xe,ye+5),point(xb,144)]
    cv2.polylines(mask,[np.array(path,np.int32)],False,255,12+2*margin)
    cv2.ellipse(mask,point(xlow,ylow+6),(6+margin,13+margin),-12,0,360,255,-1)
    cv2.line(mask,point(xlow+1,ylow+6),point(xb,ylow+22),255,8+2*margin)
    # Exclude light-colored drawer and table pixels in the annotation corridor.
    gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
    dark=(gray<77).astype(np.uint8)
    metal=(frame[:,:,2].astype(float)>frame[:,:,0].astype(float)+2)&(gray<133)
    chroma=(dark|(metal.astype(np.uint8)))*255
    keep=cv2.bitwise_and(mask,cv2.dilate(chroma,np.ones((3,3),np.uint8)))
    if not return_placement:
        return keep
    # Read the shaft edges at three rows just below its bend. Limit the search
    # where the dark field finger merges in color with the black handle.
    left_edges,right_edges=[],[]
    for row in range(min(137,max(124,ye+dy+8))-1,min(137,max(124,ye+dy+8))+2):
        frac=np.clip((row-ye-dy-5)/max(1,144-ye-dy-5),0,1)
        center=int(round(xe+dx+(xb-xe)*frac))
        inside=np.flatnonzero(gray[row,center-3:center+4]<52)
        seed=center if not len(inside) else int(center-3+inside[np.argmin(abs(inside-3))])
        left=right=seed
        while left>center-9 and gray[row,left-1]<52:left-=1
        while right<center+9 and gray[row,right+1]<52:right+=1
        if right-left<4:left,right=center-5,center+5
        left_edges.append(left);right_edges.append(right)
    return keep,(int(np.median(left_edges)),int(np.median(right_edges)))




def fit_background(src,candidate):
    # Fit the visible drawer/table context using tracked scene features above the fingers.
    gray=lambda im:cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    a,b=gray(src),gray(candidate)
    keep=np.zeros(SIZE,np.uint8);keep[25:107,12:186]=255
    pts=cv2.goodFeaturesToTrack(a,maxCorners=200,qualityLevel=.003,minDistance=3,mask=keep)
    if pts is None or len(pts)<6:return None
    dest,ok,_=cv2.calcOpticalFlowPyrLK(a,b,pts,None,winSize=(17,17),maxLevel=3)
    back,good,_=cv2.calcOpticalFlowPyrLK(b,a,dest,None,winSize=(17,17),maxLevel=3)
    use=(ok[:,0]!=0)&(good[:,0]!=0)&(np.linalg.norm((pts-back)[:,0],axis=1)<1.2)
    if use.sum()<6:return None
    matrix,inliers=cv2.estimateAffinePartial2D(pts[use],dest[use],method=cv2.RANSAC,ransacReprojThreshold=2.)
    if matrix is None or inliers.sum()<6:return None
    return matrix


def background_from_run(frame,bank,old,new,protected,variant):
    # Pixels leaving occlusion cannot be recovered exactly. Prefer registered observations
    # from the same rollout; extrapolate the short remainder from above the original finger.
    valid=(old>0)&(new==0)&(protected==0)
    h,w=SIZE; yy,xx=np.indices(SIZE,dtype=np.float32)
    result=frame.copy(); best=np.full(SIZE,1e6,np.float32)
    known=(cv2.dilate(np.maximum(old,protected),np.ones((7,7),np.uint8))==0).astype(np.float32)
    for other,other_mask in bank:
        matrix=fit_background(frame,other)
        if matrix is None:continue
        mx=(matrix[0,0]*xx+matrix[0,1]*yy+matrix[0,2]).astype(np.float32)
        my=(matrix[1,0]*xx+matrix[1,1]*yy+matrix[1,2]).astype(np.float32)
        color=cv2.remap(other,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        source_ok=(cv2.remap(other_mask,mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255)==0)&(mx>1)&(mx<w-2)&(my>1)&(my<h-2)
        weights=known*source_ok
        ksize=(29,29)
        count=cv2.boxFilter(weights,-1,ksize,normalize=False)
        diff=np.abs(color.astype(float)-frame).mean(axis=2).astype(np.float32)
        cost=cv2.boxFilter(weights*diff,-1,ksize,normalize=False)/np.maximum(count,1)
        select=valid&source_ok&(count>35)&(cost<24)&(cost<best)
        result[select]=color[select];best[select]=cost[select]
    missing=valid&(best==1e6)
    if variant=="strict":
        return result,int((valid&~missing).sum()),int(missing.sum())
    # Only formerly occluded pixels can use this fallback; reject samples from the handle.
    excluded=cv2.dilate(np.maximum(old,protected),np.ones((7,7),np.uint8))>0
    blur=cv2.medianBlur(frame,3)
    for x in np.flatnonzero(missing.any(axis=0)):
        sel=missing[:,x]; y=int(np.flatnonzero(sel)[0])
        avail=np.flatnonzero(~excluded[:y,x])
        if len(avail):result[sel,x]=np.median(blur[avail[-3:],x],axis=0).astype(np.uint8)
    return result,int((valid&~missing).sum()),int(missing.sum())


def load_bank(index,frames):
    bank=[]
    for j,b in enumerate(index):
        im=frames[b["st"]]
        hh=protect_handle(im,im,HANDLE[b["key"]][j],margin=2)
        sm=np.maximum.reduce(field_masks(b["reference"],im,b["q"]))
        bank.append((im,cv2.dilate(np.maximum(sm,hh),np.ones((9,9),np.uint8))))
    return bank


def placed_fingers(donor,edges):
    # Anchor the outer end of each finger at the image boundary. Move only its
    # inner end to the original handle. Sample exclusively inside the donor mask.
    h,w=SIZE
    yy,xx=np.indices(SIZE,dtype=np.float32)
    photo=np.zeros_like(donor)
    target=np.zeros(SIZE,np.uint8)
    for side,points,edge in zip(("left","right"),(LEFT,RIGHT),edges):
        mask=erode(poly(points),1)
        border=np.flatnonzero(mask[125])
        tip=int(border[-1] if side=="left" else border[0])
        goal=int(edge)
        mx=np.interp(xx,[0,goal,w-1],[0,tip,w-1]).astype(np.float32)
        fg=cv2.remap(mask,mx,yy,cv2.INTER_NEAREST)>0
        pix=cv2.remap(donor,mx,yy,cv2.INTER_NEAREST)
        target[fg]=255
        photo[fg]=pix[fg]
    return target,photo


def render(frame,reference,donor,width,handle,bank,placement=None):
    # Keep all original visible handle pixels, including where a transplanted finger would cover them.
    parts=field_masks(reference,frame,width)
    old=np.maximum.reduce(parts)
    target=erode(np.maximum(poly(LEFT),poly(RIGHT)),1)
    transplanted=donor
    if placement is not None:
        target,transplanted=placed_fingers(donor,placement)
    finger=(target>0)&(handle==0)
    hidden=(old>0)&(target==0)&(handle==0)
    bg,available,missing=background_from_run(frame,bank,old,target,handle,"main")
    main=bg.copy()
    main[finger]=transplanted[finger]
    # No background reconstruction: leave every non-donor pixel of the field frame unchanged.
    overlay=frame.copy()
    overlay[finger]=transplanted[finger]
    # Sensitivity check using a second reconstruction for disoccluded pixels.
    bigger=cv2.dilate(np.maximum(old,handle),np.ones((9,9),np.uint8))
    smooth=cv2.inpaint(frame,bigger,4,cv2.INPAINT_NS)
    alternate=overlay.copy()
    alternate[hidden]=smooth[hidden]
    sham=frame.copy()
    for part,closed in zip(parts,[poly(LEFT),poly(RIGHT)]):
        orig=erode(part,1)>0
        template=erode(closed,1)>0
        tip1=int(np.nonzero(orig)[0].min())
        tip2=int(np.nonzero(template)[0].min())
        for y in range(tip1,144):
            x=np.flatnonzero(orig[y])
            if not len(x):continue
            ty=round(tip2+(y-tip1)*(143-tip2)/max(1,143-tip1))
            tx=np.flatnonzero(template[ty])
            if not len(tx):continue
            mapped=np.rint(np.linspace(tx[0],tx[-1],len(x))).astype(int)
            use=handle[y,x]==0
            sham[y,x[use]]=donor[ty,mapped[use]]
    assert np.array_equal(sham[old==0],frame[old==0]) and np.array_equal(sham[handle!=0],frame[handle!=0])
    for v in (main,alternate,overlay):
        change=np.any(v!=frame,axis=-1)
        assert not change[handle!=0].any()
        assert not change[~(finger|hidden)].any()
    assert not np.any(overlay[~finger]!=frame[~finger])
    return (main,overlay,alternate,sham),dict(editable_finger_px=int(finger.sum()),old_finger_only_px=int(hidden.sum()),
                        same_run_reveal_px=available,unseen_reveal_px=missing,
                        protected_handle_px=int(np.count_nonzero(handle)),changed_px=int(np.any(main!=frame,axis=-1).sum())),(old,target,handle)
