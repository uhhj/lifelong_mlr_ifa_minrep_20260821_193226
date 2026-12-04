"""Check desktop predictions against the training decoder and exercise the normal six-axis dispatch."""
from pathlib import Path
import json
import math
import sys
import time
import numpy as np
import torch
stage=Path(sys.argv[1])
sys.path.insert(0,str(stage))
from native_six_policy import NativeSix,NATIVE
from runner import NATIVE_SIX,PROFILES,Session
from bus import State,DRIVES
p=PROFILES[NATIVE_SIX]
torch.set_num_threads(4)
model=NativeSix(p)
ds=NATIVE/"ode_cache"
X,Y,Q,ends=[np.load(ds/(name+".npy"),mmap_mode="r") for name in ("head_camera","wrist_camera","state","episode_ends")]
windows=[]
for episode in (0,25,73):
    first=0 if episode==0 else int(ends[episode-1])
    idx=(first+int(ends[episode]))//2
    head=np.array(X[idx-7:idx+1]); wrist=np.array(Y[idx-7:idx+1]); q=np.array(Q[idx-7:idx+1])
    model.history.clear();model.last_stamp=0;model.execution=None
    for i in range(8):
        pixels=np.zeros((192,416,3),np.uint8)
        pixels[:,:288]=head[i].transpose(1,2,0);pixels[:128,288:]=wrist[i].transpose(1,2,0)
        query=dict(q=q[i],execution=0,mode_at_query="preview")
        pred=model.predict_recorded(pixels,query,(i+1)*33333333)
    tq=torch.from_numpy(q)[None].cuda()
    obs=dict(overhead=torch.from_numpy(head)[None].cuda().float()/255,wrist=torch.from_numpy(wrist)[None].cuda().float()/255,agent_pos=tq)
    with torch.inference_mode(): ref=model.model.predict_action(obs,a0=tq[:,-1],eps=torch.zeros_like(tq[:,-1]))["action"][0].cpu().numpy()
    difference=np.abs(model.chunk-ref)
    assert np.allclose(model.chunk,ref,atol=2e-5,rtol=0) and np.allclose(pred,ref[0],atol=2e-5,rtol=0)
    windows.append(dict(episode=episode,index=idx,arm_max_error_rad=float(difference[:,:6].max()),width_max_error_mm=float(difference[:,6].max())))
class FakeArm:
    def __init__(self): self.rows=[]
    def start_joint_mode(self): self.began=True
    def command(self,target,receipt): self.rows.append(list(target))
now=time.monotonic_ns()
state=State(now-2_000_000_000);state.passive_fingers=True
state.status=(now,bytes([1,0,1,0,0,0,0,0]))
state.drives={i:(now,0x40) for i in DRIVES}
q=[math.radians((a+b)/2) for a,b in p["start_range"][:6]]+[66.]
state.joints.append((now,now,q[:6]));state.widths.append((now,66.,0,0))
log=[];arm=FakeArm()
s=Session(state,arm,log.append,now,b3_tracking=True,profile=p)
s.gripper=object()
forecast=q[:6]+[15.]
s.latest=dict(stamp=now,full=True,p=forecast)
s.begin(now)
s.requested=now+1
s.prediction(dict(stamp=now+1,p=forecast,q=q,full=True),now+2)
assert len(arm.rows)==1 and arm.rows[0][6]==66. and log[-1]["pika_write_sent"] is False and log[-1]["pika_target_mm"] is None
assert s.spatial_height_limit is not None and s.finish is None and s.placement is None
for age,match in ((500_000_001,"500 ms"),(15_000_000_000,"15.0")):
    later=now+age
    if age>1e9: s.beat=s.predicted=later
    try: s.watchdog(later)
    except RuntimeError as e: assert match in str(e)
    else: raise AssertionError("deadline did not trip")
result=dict(profile=NATIVE_SIX,sha256=p["sha256"],windows=windows,duration_s=p["duration"],usb_writes=0,height_limit=True,stop_ms=500)
(stage/("verified-"+NATIVE_SIX+".json")).write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))
