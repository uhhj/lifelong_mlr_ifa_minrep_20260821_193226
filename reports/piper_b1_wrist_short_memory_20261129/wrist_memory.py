"""Causal wrist view fallback with independently visible edges at each accepted tick."""
from collections import deque

import numpy as np


def compatible(observed, predicted):
    err=np.abs(observed[:3]-predicted[:3])
    return bool(np.all(err <= [32.,26.,30.]))


def depth_evidence(data,box):
    """Confirm visible wood and a side boundary at the stock minimum face depth."""
    lab,gx,_=data
    left,top,width=map(lambda u:int(round(u/2)),box[:3])
    if width<=0 or left<12 or left+width+12>=gx.shape[1] or not 136<=top<=186:
        return False
    # Image rows 396–409 span the 405 px line from the stock gate.
    depth=slice(198,205)
    mid=lab[depth,left+int(.25*width):left+int(.75*width)]
    L,A,B=np.moveaxis(mid,-1,0)
    wood=(L>=32)&(L<=184)&(A>=116)&(A<=150)&(B>=129)&(B<=157)
    if not wood.size or float(np.mean(wood))<.68:
        return False
    for col in (left,left+width):
        patch=gx[depth,col-5:col+6]
        if float(np.max(np.mean(patch>=25,axis=0)))>=.57:
            return True
    return False


class WristMemory:
    def __init__(self,edge_data,supported_box,visible_face,centered):
        self.edge_data=edge_data
        self.supported_box=supported_box
        self.visible_face=visible_face
        self.centered=centered
        self.anchors=deque(maxlen=2)
        self.last=None

    def update(self,stamp,image,opening,original,eligible):
        if self.last is None or not 0<stamp-self.last<=50_000_000:
            self.anchors.clear()
        self.last=stamp
        while self.anchors and stamp-self.anchors[0][0]>166_000_000:
            self.anchors.popleft()
        edge=self.edge_data(image)
        face=self.visible_face(image)
        direct=self.supported_box(edge,original) if original is not None else None
        if face is not None:
            face=np.asarray(face,float)
        if face is not None and direct is not None and not compatible(face,direct):
            self.anchors.clear()
            return False,"conflicting_edges",face,None
        measured=face if face is not None else direct
        expected=None
        if len(self.anchors)==2:
            (ta,a),(tb,b)=self.anchors
            if stamp-tb<=100_000_000 and tb>ta and compatible(a,b):
                expected=b.copy()
                rate=(stamp-tb)/(tb-ta)
                expected[:3]+=np.clip((b[:3]-a[:3])*rate,[-18.,-18.,-12.],[18.,18.,12.])
        source="stock_present" if original is not None else "no_recent_anchors"
        support=None
        if eligible and original is None and expected is not None:
            if face is not None and compatible(face,expected):
                support=face
                source="current_three_edges"
            elif face is not None:
                source="new_face_inconsistent"
            else:
                current=self.supported_box(edge,expected)
                if current is not None and compatible(current,expected):
                    if depth_evidence(edge,current):
                        support=current.copy()
                        # Only give credit up to the line actually checked in this image.
                        support[3]=405.-support[1]
                        source="current_top_side_and_depth"
                    else:
                        source="current_depth_missing"
                else:
                    source="current_edges_missing"
        if measured is not None:
            if self.anchors and not compatible(measured,self.anchors[-1][1]):
                self.anchors.clear()
            self.anchors.append((stamp,measured))
        passed=bool(support is not None and self.centered(support,opening))
        if support is not None and not passed:
            source="supported_face_outside_jaw"
        return passed,source,face,support
