"""Use host image memory and checkpointed vision on a shared GPU.

The optimizer still sees the original complete batch and all original loss masks.
"""
import inspect
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint

VISION_CHUNK=4

def patch_training_frames(module):
    base=module.TrainingFrames
    original=inspect.getsource(base)
    def replace_once(source,a,b):
        if source.count(a)!=1:
            raise ValueError("archived loader differs")
        return source.replace(a,b,1)
    source=replace_once(original,
        'self.x[name] = torch.from_numpy(np.load(path / (name + ".npy"))).to("cuda")',
        '''if name in ("head_camera", "wrist_camera"):
                self.x[name] = torch.from_numpy(np.load(path / (name + ".npy"), mmap_mode="c"))
            else:
                self.x[name] = torch.from_numpy(np.load(path / (name + ".npy"))).to("cuda")''')
    source=replace_once(source,'        for k, name in (("overhead", "head_camera"), ("wrist", "wrist_camera")):\n            obs[k] = self.x[name][hist].float().div_(255)',
        '''        host_indices = hist.cpu()
        for k, name in (("overhead", "head_camera"), ("wrist", "wrist_camera")):
            obs[k] = self.x[name][host_indices].to("cuda", dtype=torch.float32).div_(255)''')
    scope=dict(vars(module))
    exec(compile(source,"bounded_archived_loader","exec"),scope)
    module.TrainingFrames=scope["TrainingFrames"]

def update_encoder(model,chunk=VISION_CHUNK,force_grad=False):
    core=type(model).encode_spatial
    def encode(self,obs):
        count=len(obs["overhead"])
        if not torch.is_grad_enabled() or (not self.training and not force_grad) or count<=chunk:
            return core(self,obs)
        names=tuple(obs)
        def forward(*views):
            return core(self,dict(zip(names,views)))
        pieces=[checkpoint(forward,*(obs[name][i:i+chunk] for name in names),use_reentrant=False)
                for i in range(0,count,chunk)]
        return (
            torch.cat([x[0] for x in pieces]),
            torch.cat([x[1] for x in pieces]),
            {k:torch.cat([x[2][k] for x in pieces]) for k in pieces[0][2]},
        )
    model.encode_spatial=MethodType(encode,model)
    return model
