"""Compare archived I1 field approach with the start-matched and object-matched demonstrations."""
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

import torch
sys.path.insert(0,str(helper))
from replay import open_case, isolate
from train import load_model
from model import predict_raw
torch.set_num_threads(3)
cv2.setNumThreads(1)
isolate()
(log,)=(station.parent/'policy_runs').glob('20261207_184028_*I1*.jsonl')
header,start,sent,pairs,pixels,receipt=open_case(log)
assert receipt['execution_log_sha256']=='ec76a718f018116ec9a154939fd1b98d671165ee52280b92a8015a326d56c540'
fq=np.array([r['q'] for r in pairs[7:]])
ft=np.array([(r['stamp']-start)*1e-9 for r in pairs[7:]])
ts=read('stamps_ns')
def wood(img):
    pts=[c for i in img if (c:=ev.wood_center(i)) is not None]
    assert len(pts)>=4
    return np.median(pts,axis=0)
uv=wood(pixels[7:19,0].transpose(0,3,1,2))
def r(x):return np.round(np.array(x,dtype=float),3).tolist()
eps=meta['episodes'][:61]
idx=np.array([ep['start'] for ep in eps])
offsets=np.array([wood(im[i:i+12,0])-uv for i in idx])
du=np.linalg.norm(offsets,axis=1)
dq=np.max(abs(np.rad2deg(q[idx,:6]-fq[0,:6])),axis=1)
preset=int(dq.argmin())
nearest=int(du.argmin())
assert preset==51
def measure(s,t):
    return dict(sec=r(t),j246=r(np.degrees(s[[1,3,5]])),xyz=r(ev.pose_mm(s[:6])),jaw=r(s[6]))
def profile(states,t):
    p=ev.pose_mm(states[:,:6])
    out={}
    for tag,vec,targets in [('height',-p[:,2],[-70,-60,-50,-45,-40,-35,-30,-25]),('j2',np.rad2deg(states[:,1]),[60,65,70,72,74,76,78,80])]:
        out[tag]={}
        for u in targets:
            hits=np.where(vec>=u)[0]
            if len(hits):
                i=int(hits[0])
                out[tag][str(abs(u))]=dict(step=i,**measure(states[i],t[i]))
    return out
result=dict(receipt=receipt,field_uv=r(uv),field=profile(fq,ft),matches={},near_counts={})
for lim in (0.5,1,2,3,5):
    sel=dq<=lim
    result['near_counts'][str(lim)]=dict(count=int(sel.sum()),best_px=r(min(du[sel])),within_1_5=int((du[sel]<=1.5).sum()))
for role,j in [('start',preset),('wood',nearest),('wood_under_2deg',int(np.argmin(np.where(dq<2,du,np.inf))))]:
    ep=eps[j]
    lo,stop=ep['start'],ep['stop']
    close=ev.contact_row(a[:,6],lo,stop)
    contact=ev.contact_row(q[:,6],lo,stop)
    dt=(ts[lo:contact+1]-ts[lo])*1e-9
    record=dict(id=ep['episode_id'],px=r(du[j]),deg=r(dq[j]),xy=r(uv+offsets[j]),initial=measure(q[lo],0),
                close_s=r((ts[close]-ts[lo])*1e-9),contact=measure(q[contact],dt[-1]),profile=profile(q[lo:contact+1],dt))
    result['matches'][role]=record
    assert close<contact+8
    ids=np.arange(lo,contact+1)
    z=ev.pose_mm(q[ids,:6])[:,2]
    record['at_40_45']=dict(count=int(((z>=40)&(z<=45)).sum()))
    record['gaps_before_close']=int(gap[lo:close].sum())
    # First crossing at 45 mm, then follow until closing feedback or 20 frames later.
    h=int(ids[np.where(z<=45)[0][0]])
    b=min(h+20,contact)
    record['after_45']=dict(frames=int(b-h),seconds=r((ts[b]-ts[h])*1e-9),left=r(proj(q[b],q[h],axis(q[h,:6]))),dz=r(z[b-lo]-z[h-lo]),end=measure(q[b],dt[b-lo]))
result['field_after_45']=dict(left=r(proj(fq[70],fq[50],axis(fq[50,:6]))),dz=r(ev.pose_mm(fq[70,:6])[2]-ev.pose_mm(fq[50,:6])[2]))

# Check the first two action blocks, before repeated early replanning.
assert [x['plan']['offset'] for x in pairs[7:23]]==list(range(8))*2
p=np.array([x['p'] for x in pairs[7:]])
s=np.array([x['sent'] for x in sent])
def j4(v):return r(np.rad2deg(v[...,3]))
lo=int(idx[preset])
result['initial_comparison']={
    'field_first16_max_pred_send_deg':r(abs(np.rad2deg(s[:16,:6]-p[:16,:6])).max()),
    'field_j4_command_ends':j4(p[[7,15]]),
    'field_j4_feedback_at_0_5s':j4(fq[15]),
    'demo_j4_feedback_at_0_5s':j4(q[lo+15]),
    'demo_j4_command_at_0_5s':j4(a[lo+15]),
    'demo_j4_start_command':j4(a[lo]),
    'demo_j4_command_at_7':j4(a[lo+7]),
    'demo_j4_feedback_at_7':j4(q[lo+7]),
    'field_first16_max_age_ms':r(max((x['send_started_ns']-y['stamp'])*1e-6 for x,y in zip(sent[:16],pairs[7:23])))}
pre=np.array(pairs[7]['plan']['previous_sent'],dtype=np.float32)
images=pixels[:8].transpose(0,1,4,2,3)
initial=fq[0].astype(np.float32)
states=np.tile(initial,(3,1))
states[1,6]=q[lo,6]
states[2,6]=70
result['start_block']={}
for g in ('clean','noise','zero'):
    model=load_model(root/g/'ema_050.pt',meta,'cpu')
    pred=predict_raw(model,np.stack([images]*3),states,np.tile(pre,(3,1)))
    rec=dict(field_j4_end_by_width=j4(pred[:,-1]),reference_widths=r(states[:,6]))
    for key,j in [('preset',preset),('object',nearest)]:
        i=int(idx[j])
        assert not gap[i:i+46].any()
        rows=i+np.arange(7,40,8)
        expert=a[rows+7]
        frames=im[rows[:,None]+np.arange(-7,1)]
        teacher=predict_raw(model,frames,q[rows],a[rows-1])[:,-1]
        carry=a[rows[0]-1].copy()
        outputs=[]
        for k,frame in zip(rows,frames):
            carry=predict_raw(model,frame[None],q[k:k+1],carry[None])[0,-1]
            outputs.append(carry)
        def err(y):
            delta=ev.pose_mm(y[:,:6])-ev.pose_mm(expert[:,:6])
            return dict(median_xyz_error=r(np.median(np.linalg.norm(delta,axis=1))),last_xyz_error=r(np.linalg.norm(delta[-1])),last_z_bias=r(delta[-1,2]),last_horizontal_error=r(np.linalg.norm(delta[-1,:2])),first_j4_end=j4(y[0]))
        rec[key]=dict(first_j4_target=j4(expert[0]),teacher=err(teacher),recursive=err(np.array(outputs)))
    i=int(idx[preset])
    # Cross initial input factors individually. All start at the logged arm anchor except the last two.
    static=np.repeat(im[i:i+1],8,axis=0)
    arm0=q[i].copy()
    x=np.stack([images,images,static,im[i:i+8],im[i:i+8],im[i:i+8],im[i:i+8]])
    st=np.stack([initial,arm0,arm0,arm0,q[i+7],q[i+7],q[i+7]])
    pri=np.stack([pre,pre,pre,pre,pre,a[i],a[i+6]])
    xy=predict_raw(model,x,st,pri)
    rec['first_input_sweep_j4']=j4(xy[:,-1])
    result['start_block'][g]=rec
train_idx=read('train')
first=np.array([train_idx[train_idx>=k][0] for k in idx])
result['start_support']=dict(first_valid_offset_p10_med_p90=r(np.percentile(first-idx,[10,50,90])),width_min_median_max=r(np.percentile(q[first,6],[0,50,100])),n_wider_than_field=int((q[first,6]>=fq[0,6]).sum()),preset_first_offset=int(first[preset]-idx[preset]),preset_first_valid_width=r(q[first[preset],6]),preset_first_valid_anchor_j4=j4(a[first[preset]-1]),preset_first_valid_feedback_j4=j4(q[first[preset]]))

print(json.dumps(result,allow_nan=False))
