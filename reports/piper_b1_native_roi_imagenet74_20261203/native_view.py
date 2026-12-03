"""The fixed overhead preprocessing shared by training and frozen replay."""
import cv2
import numpy as np

ROI=(0,80,576,464)
SIZE=(288,192)
CROP=(272,176)


def overhead_chw(raw_bgr):
    if raw_bgr.shape!=(480,640,3) or raw_bgr.dtype!=np.uint8:
        raise ValueError('Expected native 640x480 BGR uint8 overhead')
    x0,y0,x1,y1=ROI
    roi=raw_bgr[y0:y1,x0:x1]
    return np.ascontiguousarray(cv2.resize(roi,SIZE,interpolation=cv2.INTER_AREA)[:,:,::-1].transpose(2,0,1))
