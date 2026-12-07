"""Read-only CPU analysis. Arguments: I1 training root, station archive, replay module directory."""
import json, sys, hashlib
from pathlib import Path
import numpy as np, cv2
root, station, helper = map(Path, sys.argv[1:4])
sys.path.insert(0, str(root/'code'))
import evaluate as ev
cache=root/'cache'
meta=json.loads((cache/'metadata.json').read_bytes())
assert meta['dataset_manifest_sha256']==ev.SOURCE_SHA
def read(k):
    return np.load(cache/(k+'.npy'),mmap_mode='r',allow_pickle=False)
q,a,im,valid,gap=map(read,['state','command','images','gripper_valid','gap_after'])
cam=json.loads((station/'wrist_camera.json').read_bytes())
def axis(q):
    origin=ev.pose_mm(q,(0,0,0))
    rot=np.stack([ev.pose_mm(q,v)-origin for v in np.eye(3)],axis=-1)
    axes=rot@np.array(cam['R'])
    ray=axes@np.array([35/cam['f'],135/cam['f'],1.])
    x=axes[...,:2,0]-ray[...,:2]*(axes[...,2,0]/ray[...,2])[...,None]
    return -x/np.linalg.norm(x,axis=-1,keepdims=True)
def proj(to,base,unit):
    return ((ev.pose_mm(to[...,:6])-ev.pose_mm(base[...,:6]))[...,:2]*unit).sum(axis=-1)
def events(ep):
    sl=slice(ep['start'],ep['stop'])
    return ev.grip_events(a[sl,6],valid[sl],gap[sl])
def wrist(i):
    rgb=im[i,1].transpose(1,2,0)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,(7,36,42),(32,244,235))
    mask[:50]=0
    mask[:,:20]=0
    mask[:,172:]=0
    _,_,stats,centers=cv2.connectedComponentsWithStats(mask)
    k=1+stats[1:,4].argmax()
    x,y,w,h,area=stats[k]
    return [*centers[k],float(w),float(h),float(area)]

from train import load_model
from model import predict_raw
import torch
torch.set_num_threads(4)
cv2.setNumThreads(1)
starts=read('train')
assert meta['index_sha256']['train']=='e7534f720a132f588faf08f0534d4600e30242ea0a3c4c8007d0a2e8da6e7574'
assert len(starts)==10243 and hashlib.sha256(starts.astype('<i8').tobytes()).hexdigest()==meta['index_sha256']['train']
def ok(v):
    x,y,w,h,area=v
    return 25<=w<=45 and 25<=h<=45 and area>500
def count(arr):
    return dict(windows=len(arr),episodes=len(set(x[0] for x in arr)))
def summary(arr):
    s=count(arr)
    if not arr:return s
    ids=np.array([x[1] for x in arr])
    e=proj(a[ids+7],a[ids-1],axis(q[ids,:6]))
    s.update(expert_left_gt_1=int((e>1).sum()),expert_left_median=round(float(np.median(e)),3))
    return s
pool=[]
overhead=[]
for j,ep in enumerate(meta['episodes'][:61]):
    lo=ep['start']
    centers=[p for i in range(lo,lo+12) if (p:=ev.wood_center(im[i,0])) is not None]
    if len(centers)>=4:overhead.append(np.median(centers,axis=0))
    end=lo+events(ep)['close']
    ids=starts[(starts>=lo)&(starts<end)&(q[starts,6]>=60)]
    for i,z in zip(ids,ev.pose_mm(q[ids,:6])[:,2]):
        if not 20<=z<=65:continue
        now,early=wrist(i),wrist(i-7)
        pool.append((j,i,z,now[0],now[0]-early[0],ok(now),ok(early)))
def summarize(lo,hi,strict):
    groups={}
    near=[r for r in pool if lo<=r[2]<=hi]
    rows=[r for r in near if r[5] and (not strict or r[6])]
    sets=dict(near=near,visible=rows)
    for x in (96,91,87):
        for v in (0,5,10):
            sub=[r for r in rows if r[3]<x and (v==0 or r[4]<-v)]
            sets[f'x{x}_drift{v}']=sub
    return {k:summary(v) for k,v in sets.items()},sets
out={}
for key,cuts in [('main',(30,55,True)),('wide',(20,65,True)),('end_only',(30,55,False))]:
    out[key],_=summarize(*cuts)
sets=summarize(30,55,True)[1]
out['overhead_count']=len(overhead)
out['overhead_p10_p90']=np.percentile(overhead,[10,90],axis=0).round(3).tolist()
out['matched_predictions']={}
for name in ['x96_drift5','x91_drift0']:
    ids=np.array([r[1] for r in sets[name]])
    units=axis(q[ids,:6])
    expert=proj(a[ids+7],a[ids-1],units)
    res={}
    for g in ('clean','noise','zero'):
        model=load_model(root/g/'ema_050.pt',meta,'cpu')
        pred=predict_raw(model,im[ids[:,None]+np.arange(-7,1)],q[ids],a[ids-1])
        score=proj(pred[:,-1],a[ids-1],units)
        res[g]=dict(left_gt_1=int((score>1).sum()),both_left_gt_1=int(((score>1)&(expert>1)).sum()),median=round(float(np.median(score)),3))
    out['matched_predictions'][name]=res

evidence={'coverage':out}

# Pair each of five failed windows with each of nine training windows.
sys.path.insert(0,str(helper))
from replay import open_case,isolate
isolate()
(log,)= (station.parent/'policy_runs').glob('20261207_184028_*I1*.jsonl')
header,start,sent,pairs,pixels,receipt=open_case(log)
assert receipt['execution_log_sha256']=='ec76a718f018116ec9a154939fd1b98d671165ee52280b92a8015a326d56c540'
rows=summarize(30,55,True)[1]['x96_drift5']
ids=np.array([r[1] for r in rows])
fi=np.arange(55,60)
fq=np.float32([pairs[i+7]['q'] for i in fi])
indices=np.searchsorted([s['send_finished_ns'] for s in sent],[pairs[i+7]['stamp'] for i in fi],side='right')-1
fa=np.float32([sent[i]['sent'] for i in indices])
demo=im[ids[:,None]+np.arange(-7,1)]
field=pixels[fi[:,None]+np.arange(8)].transpose(0,1,2,5,3,4)
states=np.vstack([fq,q[ids]])
anchors=np.vstack([fa,a[ids-1]])
frames=np.concatenate([field,demo])
f=np.repeat(np.arange(len(fi)),len(ids))
t=np.tile(len(fi)+np.arange(len(ids)),len(fi))
out={}
def numbers(u):
    return dict(positive=int((u>1).sum()),negative=int((u<-1).sum()),med=round(float(np.median(u)),3),per_field=np.median(u.reshape(len(fi),len(ids)),axis=1).round(2).tolist())
with torch.inference_mode():
    for g in ('clean','noise','zero'):
        m=load_model(root/g/'ema_050.pt',meta,'cpu')
        emb=m.encode(torch.from_numpy(frames.reshape(-1,*frames.shape[2:])),torch.arange(len(frames)*8).view(-1,8))
        out[g]={}
        for name,images,pose,anchor in [('FFF',f,f,f),('TFF',t,f,f),('FTT',f,t,t),('TTT',t,t,t)]:
            obs=m.state_normalized(torch.from_numpy(states[pose]))
            init=m.command_normalized(torch.from_numpy(anchors[anchor]))[:,:6]
            y=m.integrate(init,obs,emb[images])[:,-1]*m.command_scale[:6]+m.command_center[:6]
            u=proj(y.numpy(),anchors[anchor],axis(states[pose,:6]))
            out[g][name]=numbers(u)

evidence['cross']=out
# Do not mix arm targets and feedback from unrelated poses in the main comparison.
# As a sensitivity check only, replace the width input with its demonstration value.
evidence['width_only']={}
with torch.inference_mode():
    for g in ('clean','noise','zero'):
        m=load_model(root/g/'ema_050.pt',meta,'cpu')
        obs=states[f].copy()
        obs[:,6]=states[t,6]
        pred=predict_raw(m,frames[f],obs,anchors[f])
        evidence['width_only'][g]=numbers(proj(pred[:,-1],anchors[f],axis(states[f,:6])))


# Evaluate frozen epochs on the same field observations and the validation split.
fi=np.arange(50,70)
fq=np.float32([pairs[i+7]['q'] for i in fi])
indices=np.searchsorted([s['send_finished_ns'] for s in sent],[pairs[i+7]['stamp'] for i in fi],side='right')-1
fa=np.float32([sent[i]['sent'] for i in indices])
cases=[]
for ep in meta['episodes'][61:69]:
    case,reason=ev.case_for(ep,im,q,read('val'),events(ep))
    if case: cases.append(case)
matches,_=ev.pair_candidates(cases,q)
rows=np.array([i for m in matches for i in m['global_rows']])
unit=np.array([np.array(m['unit_xy'])*s for m in matches for s in (1,-1)])
cameras=np.r_[rows,rows.reshape(-1,2)[:,::-1].ravel()]
vr,history=np.unique(cameras[:,None]+np.arange(-7,1),return_inverse=True)
frames=np.concatenate([pixels[50:77].transpose(0,1,4,2,3),im[vr]])
hist=np.vstack([np.arange(len(fi))[:,None]+np.arange(8),27+history.reshape(-1,8)])
obs=np.vstack([fq,q[rows],q[rows]])
prev=np.vstack([fa,a[rows-1],a[rows-1]])
def med(x):return round(float(np.median(x)),3)
out=dict(validation_pairs=len(matches),episodes=len(cases),checkpoints={})
with torch.inference_mode():
    for group in ('clean','noise','zero'):
        for epoch in (20,35,50):
            ckpt=root/group/('ema_%03d.pt'%epoch)
            model=load_model(ckpt,meta,'cpu')
            y=model.denormalize(model(torch.from_numpy(frames),torch.from_numpy(hist),model.state_normalized(torch.from_numpy(obs)),model.command_normalized(torch.from_numpy(prev))[:,:6])).numpy()
            u=proj(y[:len(fi),-1],fa,axis(fq[:,:6]))
            base,swap=np.split(y[len(fi):,-1],2)
            d=proj(swap,base,unit)
            out['checkpoints'][group+str(epoch)]=dict(sha=ev.sha(ckpt),field_medians=[med(u[:5]),med(u[5:10]),med(u[10:])],field_left_55_59=int((u[5:10]>0).sum()),val_positive=int((d>1).sum()),val_negative=int((d<-1).sum()),val_median=med(d))

evidence['epochs']=out
evidence['train_index']=meta['index_sha256']['train']
evidence['log_digest']=receipt['execution_log_sha256']
print(json.dumps(evidence,allow_nan=False))
