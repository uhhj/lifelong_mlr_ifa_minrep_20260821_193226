"""Causal B1 approach candidate. Inputs are timestamped images and measured posture."""
from collections import deque
from dataclasses import dataclass
import cv2
import numpy as np
from b1_alignment_gate import OVERHEAD_TOLERANCE_MM, wrist_block
from b1_coupled_approach import EDGE_EIGHT_STEP_MM, XY_EIGHT_STEP_MM, XY_READY_MM, plan
from b1_height_relative import BLOCK_WIDTH_MM, features, vector
from b1_height_vision import fingertip
from overhead_track import visible_square
from wrist_cue import table_direction


@dataclass(frozen=True)
class Target:
    xy: object
    full: bool
    source: str
    axis: object
    wrist_mm: object
    overhead_state: str
    center_uv: object
    edge_only: bool


def wood_faces(frame, limits):
    """Complete square wooden faces with a polygon boundary, including tilted faces."""
    small=cv2.resize(frame,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    lab=cv2.cvtColor(cv2.GaussianBlur(small,(3,3),0),cv2.COLOR_BGR2LAB)
    found=[]
    for lo,hi in [((40,122,131),(211,144,146)),((42,123,130),(218,143,151))]:
        mask=cv2.inRange(lab,lo,hi)
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c)<(limits[0]/2)**2*.60:
                continue
            poly=cv2.approxPolyDP(c,.035*cv2.arcLength(c,True),True)
            if len(poly)!=4 or not cv2.isContourConvex(poly):
                continue
            quad=2.*poly[:,0,:]
            edge=np.roll(quad,-1,axis=0)-quad
            lens=np.linalg.norm(edge,axis=1)
            if lens.min()<limits[0] or lens.max()>limits[1] or lens.min()/lens.max()<.59:
                continue
            if np.max(abs(np.sum(edge*np.roll(edge,-1,axis=0),axis=1)/(lens*np.roll(lens,-1))))>.48:
                continue
            if np.any(quad.min(axis=0)<3) or np.any(quad.max(axis=0)>np.array(frame.shape[:2][::-1])-4):
                continue
            x,y=quad.mean(axis=0)
            # Horizontal spans of the wooden face set the lateral optical scale.
            width=float(np.mean(np.sort(abs(edge[:,0]))[-2:]))
            if width<limits[0]*.8:
                continue
            found.append((np.array([x,y]),width,float(quad[:,1].max())))
    return found


def one_sided_boundary(image,jaw,tip_span,opening):
    """A wooden strip below a mat boundary gives a conservative lateral bearing."""
    lab=cv2.cvtColor(cv2.resize(image,(320,240),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2LAB)
    L,A,B=cv2.split(lab.astype(float))
    wood=(L>39)&(L<217)&(A>=122)&(A<=145)&(B>=130)&(B<=155)
    mat=((A>148)&(A-B>4))|((A<124)&(B>147))
    width=tip_span*BLOCK_WIDTH_MM/opening/2
    mask=(wood*255).astype(np.uint8)
    lines=cv2.createLineSegmentDetector().detect(mask)[0]
    if lines is None:
        return None
    offsets=[]
    for x0,y0,x1,y1 in lines[:,0]:
        if abs(x1-x0)<.50*width or abs(x1-x0)>1.9*width or abs(y1-y0)>.55*abs(x1-x0):
            continue
        xx=np.rint(np.linspace(x0,x1,26)).astype(int)[2:-2]
        yy=np.rint(np.linspace(y0,y1,26)).astype(int)[2:-2]
        if yy.min()<72 or yy.max()+18>=240 or abs(yy.mean()-jaw[1]/2)>1.68*width:
            continue
        above=mat[yy-4,xx]|mat[yy-7,xx]
        inside=wood[yy+5,xx]&wood[yy+13,xx]
        if np.mean(above&inside)<.72:
            continue
        # A partial edge can only certify the signed lower bound. Assume the unseen
        # part fills the remainder of a whole face before accepting either side.
        mid=xx.mean()-jaw[0]/2
        margin=max(0.,1.3*width-np.ptp(xx))/2
        residual=np.sign(mid)*max(0.,abs(mid)-margin)*opening/(tip_span/2)
        if abs(residual)>XY_READY_MM:
            offsets.append(residual)
    if not offsets or min(offsets)*max(offsets)<=0:
        return None
    return float(min(offsets,key=abs))


def prepare_wrist_observation(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    b,g,r=cv2.split(image)
    chroma=cv2.subtract(cv2.max(cv2.max(b,g),r),cv2.min(cv2.min(b,g),r))
    left=fingertip(gray,chroma,0,307,'left')
    right=fingertip(gray,chroma,396,640,'right')
    return left,right,wood_faces(image,(56,230))


def wrist_measure(image, stock, face, rotation, camera, opening, prepared=None):
    left,right,faces=prepared if prepared is not None else prepare_wrist_observation(image)
    axis=table_direction(rotation,camera,'right')
    if left is None or right is None or axis is None or abs(left[1]-right[1])>25:
        return None
    jaw=np.mean([left,right],axis=0)
    boxes=[]
    for box in (stock,face):
        if box is not None:
            x,y,w,h=box
            if y+h<image.shape[0]-4 and h>=.55*w:
                boxes.append((np.array([x+w/2,y+h/2]),w,y+h))
    boxes.extend(faces)
    usable=[b for b in boxes if b[1]>=70 and abs(b[0][1]-jaw[1])<=1.15*b[1]
            and b[2]>=jaw[1]-.45*b[1] and abs(b[0][0]-jaw[0])<=1.6*b[1]]
    if not usable:
        residual=one_sided_boundary(image,jaw,right[0]-left[0],opening) if opening>=BLOCK_WIDTH_MM else None
        return (residual,np.asarray(axis),True) if residual is not None else None
    centers=np.array([b[0] for b in usable])
    widths=np.array([b[1] for b in usable])
    if np.ptp(centers[:,0])>.27*np.median(widths) or max(widths)>1.6*min(widths):
        return None
    displacement=(float(np.median(centers[:,0]))-jaw[0])*BLOCK_WIDTH_MM/np.median(widths)
    return float(displacement),np.asarray(axis),False


class SharedLocator:
    def __init__(self,table,camera):
        self.table=np.asarray(table)
        self.camera=camera
        self.reset()

    def reset(self):
        self.previous=0
        self.anchor=None
        self.seen=0
        self.last_candidate=0
        self.recent=deque(maxlen=3)
        self.wrist=deque(maxlen=3)

    def observe(self,stamp,overhead,wrist,proposal,stock,face,rotation,xyz,opening,prepared=None):
        if not 0<stamp-self.previous<=70_000_000:
            self.reset()
        self.previous=stamp
        # Cross-check a local visible contour against the heatmap proposal.
        square=visible_square(overhead,np.asarray(proposal)) if proposal is not None else None
        state='missing'
        if stamp-self.last_candidate>200_000_000:
            self.recent.clear()
        if square is not None:
            point=np.r_[square,1.]@self.table
            self.last_candidate=stamp
            if self.anchor is not None and np.linalg.norm(point-self.anchor)>10:
                state='jump_rejected'
                self.recent.clear()
            else:
                if self.recent and np.linalg.norm(point-self.recent[-1])>6:
                    self.recent.clear()
                self.recent.append(point)
                if len(self.recent)==3:
                    candidate=np.median(self.recent,axis=0)
                    # Keep the first confirmed tabletop point as the stationary reference.
                    if self.anchor is None:
                        self.anchor=candidate
                    self.seen=stamp
                    state='visible'
        # An unseen or relocated object needs fresh evidence before it can authorize closure.
        fresh=self.anchor is not None and state!='jump_rejected' and stamp-self.seen<=2_000_000_000
        if fresh and state=='missing':
            state='held'
        measure=wrist_measure(wrist,stock,face,rotation,self.camera,opening,prepared)
        if measure is None:
            self.wrist.clear()
        else:
            delta,axis,edge=measure
            if self.wrist and (np.sign(delta)!=np.sign(self.wrist[-1][0]) or
                    (not edge and not self.wrist[-1][1] and abs(delta-self.wrist[-1][0])>6)):
                self.wrist.clear()
            self.wrist.append((delta,edge))
        reliable=len(self.wrist)==3
        # Keep the anchor for reacquisition, but do not drive on an old view alone.
        # The console already uses a 100 ms freshness budget for its observations.
        if fresh and stamp-self.seen>100_000_000 and not reliable:
            fresh=False
            state='held_unconfirmed'
        target=self.anchor.copy() if fresh else None
        axis=measure[1] if reliable else None
        residual=float(np.median([x for x,_ in self.wrist])) if reliable else None
        edge_only=reliable and any(edge for _,edge in self.wrist)
        source='overhead' if fresh else 'unknown'
        if reliable:
            source='fused' if fresh else 'wrist_lateral_only'
            if not fresh:
                target=np.asarray(xyz[:2]).copy()
            rel=target-xyz[:2]
            target+=axis*(residual-rel@axis)
        # A partial wrist observation measures one component. Its unknown component
        # must never count as evidence of 2-D alignment for the original gate.
        return Target(target,bool(fresh),source,axis,residual,state,square,edge_only)

    def original_grasp(self,target,observer,prepared,stamp,wrist,q,pose,xyz,stock,calibration):
        d=float(np.linalg.norm(target.xy-xyz[:2])) if target.full else None
        if target.edge_only or d is None or d>OVERHEAD_TOLERANCE_MM:
            return False
        evidence=observer.update(stamp,wrist,q,pose,xyz.tolist(),
                   dict(distance_mm=d,wrist_box=stock,stamp=stamp),prepared,include_geometry=True)
        xy=None
        if evidence['wrist_ok'] and evidence['geometry']['pixels'] is not None:
            inputs,_=features(evidence['geometry'],'fused')
            xy=np.array([vector(fit,np.asarray(inputs)) for fit in calibration['xy_fits']])
        h=evidence['wrist_height_mm'] if evidence['height_source']=='settled_wrist' else evidence['relative_height_mm']
        return plan(wrist_xy=xy,overhead_near=evidence['overhead_ok'],height=h,
                    wrist_height=evidence['wrist_height_mm'],height_ready=evidence['height_source'] is not None).ready


def corrected_chunk(target,base,head,feat,q,tip,dh):
    """Use a single table point for the learned head and the lateral wrist correction."""
    import torch
    from relative_station_ik import solve
    if target.xy is None or (not target.full and abs(target.wrist_mm)<=XY_READY_MM):
        # Hold the already acknowledged command. Replacing it with a lagging
        # encoder sample would ask the arm to reverse on loss of vision.
        reference=feat['anchor'][0].cpu().numpy()
        out=np.tile(reference,(8,1))
        out[:,6]=base[:,6]
        return out,'hold'
    origin=feat['origin'][0].cpu().numpy()
    if target.axis is not None and abs(target.wrist_mm)>XY_READY_MM:
        along=float((target.xy-origin[:2])@target.axis)
        cap=EDGE_EIGHT_STEP_MM if target.edge_only else XY_EIGHT_STEP_MM
        step=np.clip(along,-cap,cap)*target.axis
        anchor=np.tile(q,(8,1))
        anchor[:,6]=base[:,6]
        ans,_=solve(anchor,np.arange(1,9)[:,None]*step/8,tip,dh)
        return ans,'wrist'
    table=head.table
    point=torch.as_tensor(target.xy,device=table.device,dtype=table.dtype)
    local=dict(feat,uv=((point-table[2])@torch.linalg.inv(table[:2]))[None])
    wanted,_,_=head(local)
    offset=(wanted-local['baseline'][:,:,:2])[0].cpu().numpy()
    ans,_=solve(base,offset,tip,dh)
    return ans,'shared_ode'
