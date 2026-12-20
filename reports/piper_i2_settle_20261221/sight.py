"""Wrist measurement used as a continuous input, in the 192 by 144 model image."""
import numpy as np
def bands(view):
    # Centroid, support and spread at several heights. Keep ambiguous data.
    g=view.astype('f').mean(1)
    a=[]
    axis=np.arange(55,146,dtype='f')-106.35
    for lo,hi in [(84,91),(91,97),(97,102),(102,106)]:
        p=g[:,lo:hi,55:146]
        w=(1./(1.+np.exp((p-53.)/6.))).mean(1)
        mid=(axis*w).sum(1)/(w.sum(1)+.02)
        sd=np.sqrt((((axis-mid[:,None])**2)*w).sum(1)/(w.sum(1)+.02))
        a.extend([mid,w.sum(1),sd])
    return np.stack(a,1)
def check():
 from anchors import frames,C,read,pos,D
 b=frames();p=pos(b['state'][:,:6])
 rows=[]
 for e in read(D/'anchors_train_private.json'):
    if not e: continue
    j=np.arange(e['c']-6,e['c']+4)
    x=bands(b['images'][j,1])
    rows.append(np.c_[p[j],x])
 a=np.stack(rows)
 print('c -6,0,3',np.percentile(a[:,[0,6,9]],[10,50,90],0).round(1))
 for h in (1,4,8):
    d=(a[:,h:]-a[:,:-h]).reshape(-1,a.shape[-1])
    coef=np.linalg.lstsq(d[:,:3],d[:,[3,6,9,12]],rcond=None)[0]
    print(h,coef.round(2))
if __name__=='__main__':check()
