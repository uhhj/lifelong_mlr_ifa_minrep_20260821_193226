"""Paired views and reference trajectories, from the frozen 50 training episodes."""
from inputs import *
from scipy.spatial.transform import Rotation
from preview import match
def gray(v):
    return cv2.cvtColor(v.transpose(1,2,0),cv2.COLOR_RGB2GRAY)
def observed(views):
    return np.median([[gray(v[0]),gray(v[1])] for v in views],axis=0).astype('uint8')
def anchor():
    ids=np.array([m['start'] for m in train])
    pose=state[ids,:6].astype(float)
    return pose,np.stack([observed(images[i:i+8]) for i in ids])
def estimate(bank,q,views):
    pose,refs=bank
    order=np.argsort(np.linalg.norm(pose-q[:6],axis=1))[:7]
    ref=observed(views)
    obs=[]
    for j in order:
        # Predominantly vertical shifts of arm silhouette, stationary drawer and wrist handle.
        arm=match(refs[j][0],ref[0],(22,31,62,64),18,18)
        scene=match(refs[j][0],ref[0],(76,19,100,43),15,20)
        handle=match(refs[j][1],ref[1],(11,34,51,75),35,46)
        obs.append([arm[1],scene[1],handle[1],arm[2],handle[2]])
    arm,scene,handle,ka,kh=np.median(obs,axis=0)
    return [arm,scene,handle,ka,kh]
def diagnostics():
    bank=anchor()
    out=[]
    for f in files:
        r,start,a,h=get(f)
        out.append(estimate(bank,a[0]['q'],rgb(f,h[0])))
    return out
if __name__=='__main__':print(json.dumps(diagnostics()))
