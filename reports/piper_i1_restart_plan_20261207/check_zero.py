"""Offline I1 startup audit. Args: training run directory and archived station directory."""
from pathlib import Path
import sys, json, hashlib
from decimal import Decimal
import numpy as np
import cv2

root,station = map(Path,sys.argv[1:3])
sys.path.insert(0,str(root/'code'))
import evaluate as ev
data=station.parent/'expert_sets/I1_20261206_77_v2'
raw=station.parent/'recordings'
cache=root/'cache'
def sha(b):return hashlib.sha256(b).hexdigest()
def read(key):return np.load(cache/(key+'.npy'),mmap_mode='r',allow_pickle=False)
def checked(p,s):
    b=p.read_bytes()
    assert sha(b)==s
    return b
def vec(r,k):
    v=r[k]
    return np.array([*v['joints_rad'],v['gripper_mm']]) if v else None
def r(x):return np.round(np.asarray(x,dtype=float),4).tolist()
def stats(x):
    return r(np.percentile(x,[0,10,50,90,100])) if len(x) else None
def load_rgb(folder,stem):
    pair=[]
    for view in ('overhead','wrist'):
        x=cv2.imread(str(folder/'camera/color'/view/(stem+'.jpg')))
        assert x is not None and x.shape==(480,640,3)
        pair.append(cv2.resize(x,(192,144),interpolation=cv2.INTER_AREA)[:,:,::-1].transpose(2,0,1))
    return np.stack(pair)
def stems_at(folder):
    return sorted(x.stem for x in (folder/'camera/color/overhead').glob('*.jpg'))
meta=json.loads((cache/'metadata.json').read_bytes())
assert meta['dataset_manifest_sha256']==ev.SOURCE_SHA
manifest=json.loads(checked(data/'manifest.json',ev.SOURCE_SHA))
eps=meta['episodes']
episodes=sorted(manifest['episodes'],key=lambda e:e['episode_id'])
assert len(episodes)==len(eps)==77
q,a,im,gap=map(read,['state','command','images','gap_after'])
cv2.setNumThreads(1)

from train import load_model
import torch
torch.set_num_threads(4)
eligible=set(json.loads(sys.argv[3]))
entries=[]
for ep,n in zip(eps,episodes):
    key=ep['episode_id']
    if key not in eligible:continue
    lo=ep['start']
    c=n['source_rows_inclusive'][0]
    f=raw/key/'episode0'
    stems=stems_at(f)
    assert c>=7
    hist=np.stack([load_rgb(f,stems[i]) for i in range(c-7,c)])
    entries.append((ep['split'],key,lo,hist))
def scores(pred,expert):
    diff=ev.pose_mm(pred)-ev.pose_mm(expert)
    return np.linalg.norm(diff,axis=-1)

from model import predict_raw
m=load_model(root/'zero'/'ema_050.pt',meta,'cpu')
ids=np.array([x[2] for x in entries])
origins=q[ids].copy()
errors=[]
# Independent direct predict_raw calls, concatenate the two experimental arms.
for j in range(5):
    t=ids+8*j
    histories=[]
    for entry,k in zip(entries,t):
        if j==0:
            histories.append(np.concatenate([entry[3],im[k:k+1]],axis=0))
        else:
            histories.append(im[k-7:k+1])
    obs=q[t]
    first=q[ids] if j==0 else a[t-1]
    both=np.concatenate([first,origins],axis=0)
    preds=predict_raw(m,np.stack(histories+histories),np.tile(obs,(2,1)),both)[:,-1]
    teacher,origins=np.split(preds,2)
    errors.append(np.stack([scores(y[:,:6],a[t+7,:6]) for y in [teacher,origins]]))
err=np.stack(errors,axis=-1)
out={}
for split in ('train','val','test'):
    subset=np.array([x[0]==split for x in entries])
    out[split]=r(np.median(err[:,subset],axis=1))
print(json.dumps(out,allow_nan=False))
