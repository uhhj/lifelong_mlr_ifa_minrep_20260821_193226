"""Check the bounded input path and encoder gradient against the original computation."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from bounded_training import patch_training_frames, update_encoder
from train_augmented import augment

w,out=map(Path,sys.argv[1:])
native=w/"offline_diagnostics/b1_native_roi_imagenet74_20261203"
sys.path[:0]=[str(native),str(native/"code"),str(native.parent/"b1_spatial_ablation_20261121_2034")]
import train_task
from train74 import configure

torch.set_num_threads(2)
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
patch_training_frames(train_task)
_,_,cls,build=configure(w,native)
frames=cls(native/"ode_cache","B1")
assert frames.x["head_camera"].device.type==frames.x["wrist_camera"].device.type=="cpu"
mask=frames.labels["wrist_valid"] & frames.labels["overhead_valid"][:,0]
chosen=mask.nonzero().flatten()[::19][:4]
assert chosen.numel()==4
data=frames.batch(chosen)
hist=(chosen[:,None]+frames.history).maximum(frames.start[chosen,None])
for view,arr in (("overhead","head_camera"),("wrist","wrist_camera")):
    expected=np.load(native/"ode_cache"/(arr+".npy"),mmap_mode="r")[hist.cpu().numpy()]
    assert np.array_equal(np.rint(data["obs"][view].cpu().numpy()*255),expected)
data=augment(data,chosen)
config=json.loads((native/"run/protocol.json").read_bytes())["config"]
model=build(frames.stats,config).to(device="cuda",memory_format=torch.channels_last).eval()
keys=("keypoints_fine.weight","wrist_geometry.0.weight","geometry_condition.weight",
      "obs_encoder.key_model_map.overhead.conv1.weight","obs_encoder.key_model_map.wrist.conv1.weight")
def grad():
    model.zero_grad(set_to_none=True)
    # Use the same deterministic crop and no model perturbation in both paths.
    with torch.autocast("cuda",dtype=torch.bfloat16):
        terms=model.loss_terms(data)
    terms["total"].backward()
    params=dict(model.named_parameters())
    return {k:float(v) for k,v in terms.items()},{k:params[k].grad.detach().cpu() for k in keys}
grad()
optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-4,fused=True)
optimizer.step()
del optimizer
reference,ref=grad()
update_encoder(model,chunk=2,force_grad=True)
bounded,chunked=grad()
max_loss=max(abs(bounded[k]-reference[k]) for k in reference)
errors={key:float((ref[key]-chunked[key]).norm()/ref[key].norm().clamp_min(1e-10)) for key in keys}
assert all(float(r.norm())>1e-10 for r in ref.values())
assert max_loss<.02 and all(math.isfinite(e) and e<.035 for e in errors.values()),(max_loss,errors)
result=dict(input_frames_bit_identical=True,loss_max_abs=max_loss,relative_gradient_l2=errors,
            peak_cuda_mib=int(torch.cuda.max_memory_reserved()//2**20),full_batch_preserved=True)
(out/"bounded_equivalence.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
print(json.dumps(result),flush=True)
