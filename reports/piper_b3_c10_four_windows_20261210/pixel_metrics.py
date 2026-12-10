"""Measure visible light gaps in original 192x144 wrist frames at the same scan line."""
from itertools import groupby
from pathlib import Path
import json
import cv2
import numpy as np

# Dark interior points in the left finger, shaft, right finger, then (x,y) on the upper bar.
MARKS={"185124":(78,122,140,112,92),"185250":(82,121,137,111,110),
       "185443":(78,97,135,90,107),"demo":(95,108,122,97,71)}

def bright_interval(values,origin,threshold):
    start=origin
    best=(origin,0)
    for bright,pixels in groupby(values>threshold):
        length=sum(1 for p in pixels)
        if bright and length>best[1]:best=start,length
        start+=length
    return best

def measure(key,im):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    left,shaft,right,x,y=MARKS[key]
    def intervals(row,level):
        return [bright_interval(gray[row,a:b+1],a,level) for a,b in [(left,shaft),(shaft,right)]]
    main=intervals(125,45)
    robust=[intervals(yc,tc) for yc in (124,125,126) for tc in (35,45,55)]
    cross=[]
    for xc in range(x-2,x+3):
        dark=np.flatnonzero(gray[y-7:y+8,xc]<47)
        assert len(dark)>2
        cross.append(float(np.median(dark)+y-7))
    return dict(gap_left_right_px=[g[1] for g in main], intervals_x_length=main,scan_y=125,
        gap_left_right_ranges=[[min(s[side][1] for s in robust),max(s[side][1] for s in robust)] for side in (0,1)],
        upper_bar_x=x, upper_bar_center_y=float(np.median(cross)))

def measure_folder(folder):
    return {k:measure(k,cv2.imdecode(np.frombuffer((folder/(k+"_7.png")).read_bytes(),np.uint8),cv2.IMREAD_COLOR)) for k in MARKS}
