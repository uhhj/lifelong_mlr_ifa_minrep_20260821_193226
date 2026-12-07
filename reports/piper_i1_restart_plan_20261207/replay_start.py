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
def batch_run(group,group_entries,K):
    ids=np.array([x[2] for x in group_entries])
    assert all(not gap[i:i+8*K-1].any() for i in ids)
    m=load_model(root/group/'ema_050.pt',meta,'cpu')
    codes=[]
    obs=[]
    for j in range(K):
        seq=ids+8*j
        images=np.stack([np.concatenate((x[3], im[x[2]:x[2]+1])) for x in group_entries]) if j==0 else im[seq[:,None]+np.arange(-7,1)]
        codes.append(torch.cat([m.encode(b.flatten(0,1),torch.arange(len(b)*8).reshape(-1,8)) for b in torch.from_numpy(images).split(6)]))
        obs.append(m.state_normalized(torch.from_numpy(q[seq])))
    expert=a[ids[:,None]+np.arange(7,K*8,8),:6]
    def predict(start,block):
        arm=m.integrate((start-m.command_center[:6])/m.command_scale[:6],obs[block],codes[block])
        return arm*m.command_scale[:6]+m.command_center[:6]
    init=torch.from_numpy(q[ids,:6])
    first=predict(init,0)
    def chain(mode):
        prev=init
        traj=[]
        for j in range(K):
            if j and mode=='reset':
                prev=torch.from_numpy(a[ids+8*j-1,:6])
            y=first if j==0 else predict(prev,j)
            if mode=='rate30':
                for step in range(8):
                    prev=prev+(y[:,step]-prev).clamp(-np.deg2rad(.8),np.deg2rad(.8))
            else:
                prev=y[:,-1]
            traj.append(prev.numpy())
        return np.stack(traj,axis=1)
    reset=chain('reset')
    free=chain('recursive')
    rate=chain('rate30')
    assert np.array_equal(reset[:,0],free[:,0])
    A,B,C=[scores(x,expert) for x in (reset,free,rate)]
    result={}
    for split in ('train','val','test','preset'):
        ix=np.array([x[0]==split if split!='preset' else '222617_' in x[1] for x in group_entries])
        if not ix.any():continue
        def md(v):return r(np.median(v[ix],axis=0))
        sign=np.degrees(expert[:,0,3]-q[ids,3])
        confident=ix&(abs(sign)>.15)
        direction=np.degrees(reset[:,0,3]-q[ids,3])
        block=dict(n=int(ix.sum()),j4_support=int(confident.sum()),j4_same=int(((sign*direction>0)&confident).sum()),first_xyz_p90=r(np.percentile(A[ix,0],90)),reset_med=md(A),recursive_med=md(B),rate30_med=md(C))
        if K>1:
            paired=(B[:,1:]-A[:,1:]).mean(1)
            block.update(worse=int((paired[ix]>0).sum()),delta_mean_episode_med=md(paired),delta_first_to_fifth=md(B[:,-1]-A[:,-1]))
        if split=='preset':
            block.update(first_target_j4=r(np.degrees(expert[ix,0,3][0])),first_prediction_j4=r(np.degrees(reset[ix,0,3][0])))
        result[split]=block
    return result

out={}
with torch.inference_mode():
    for group in ['clean','noise','zero']:
        out[group]=batch_run(group,entries,5)
print(json.dumps(out,allow_nan=False))
