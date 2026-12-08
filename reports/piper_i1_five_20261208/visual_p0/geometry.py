"""Read-only image-space audit on the existing 192x144 paired image previews."""
import base64
import cv2
import numpy as np

def decode(s):
    raw = cv2.imdecode(np.frombuffer(base64.b64decode(s), dtype=np.uint8), cv2.IMREAD_COLOR)
    if raw is None or raw.shape != (144, 384, 3):
        raise ValueError('Expected a 384 × 144 BGR preview.')
    return raw

def measure(preview, view, threshold=29):
    image = preview[:, 192*view:192*(view+1)]
    b, g, r = cv2.split(image.astype('float32'))
    mask = ((r-g>threshold)&(r-b>threshold-5)&(g>66)&(b>75)).astype('uint8')
    if view == 0:
        mask[:, :84] = 0
        mask[:, 156:] = 0
    else:
        mask[62:] = 0
    n, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return {}
    k = 1 + stats[1:,4].argmax()
    y, x = np.where(labels == k)
    if view == 0:
        points = [(i, int(x[y==i].min())) for i in range(52,79) if np.any(y==i)]
    else:
        points = [(i, int(y[x==i].max())) for i in range(40,81) if np.any(x==i)]
    obj = {'centroid':np.round(centers[k], 3).tolist(), 'pixels':int(stats[k,4])}
    if len(points) >= 26:
        a, c = np.polyfit(*np.array(points).T,1)
        obj.update(angle=round(float(np.degrees(np.arctan(a))),3), fit=[round(float(a),5),round(float(c),5)], n=len(points))
    if view and np.any(y==6):
        obj['right_at_y6'] = int(x[y==6].max())
    return obj
