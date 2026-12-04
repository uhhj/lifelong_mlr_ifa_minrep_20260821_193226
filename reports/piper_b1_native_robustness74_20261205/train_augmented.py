"""Run the frozen native ROI trainer with shared-history observation augmentation."""
import argparse
import importlib
import json
import math
from pathlib import Path
import sys

import torch
from torch.nn.functional import grid_sample

SETTINGS = dict(translation_px=5., rotation_deg=2., spatial_probability=.65,
                color_probability=.8, brightness=.12, contrast=.15, saturation=.12,
                joint_noise_std_deg=.22, joint_noise_clip_deg=.6, augmentation_seed=20261204)

def rotate(xy, cos, sin):
    x,y=xy.unbind(-1)
    return torch.stack((cos*x-sin*y,sin*x+cos*y),dim=-1)

def spatial_warp(images, shift, degrees, points=None):
    count, history, channels, h, w = images.shape
    cy,cx=(h-1)/2,(w-1)/2
    center=images.new_tensor([cx,cy])
    ys,xs=torch.meshgrid(torch.arange(h,device=images.device),torch.arange(w,device=images.device),indexing="ij")
    xy=torch.stack((xs,ys),dim=-1).to(images.dtype)
    angle=degrees.deg2rad()
    cos,sin=angle.cos(),angle.sin()
    # grid_sample maps output pixels back into the cached image.
    sample=rotate(xy[None]-center-shift[:,None,None],cos[:,None,None],-sin[:,None,None])+center
    sample=(sample+.5) * images.new_tensor([2/w,2/h])-1
    warped=grid_sample(images.flatten(1,2),sample,mode="bilinear",padding_mode="border",align_corners=False)
    # Native overhead supervision uses legacy 128-pixel letterbox coordinates.
    if points is not None:
        scale=.4
        offset=images.new_tensor([0.,32.])
        pixels=(points+.5-offset)/scale-.5
        updated=rotate(pixels-center,cos[:,None,None],sin[:,None,None])+center+shift[:,None,None]
        points=(updated+.5)*scale+offset-.5
    return warped.reshape_as(images),points

def color_jitter(images, factors):
    gray=(images * images.new_tensor([.299,.587,.114])[None,None,:,None,None]).sum(dim=2,keepdim=True)
    b,c,s=(x[:,None,None,None,None] for x in factors.T)
    images=((images-gray)*s+gray)*b
    # A shared reference for the entire history avoids flicker and preserves frame-to-frame brightness differences.
    mean=images.mean(dim=(1,2,3,4),keepdim=True)
    return ((images-mean)*c+mean).clamp_(0,1)

def augment(batch, idx):
    device=idx.device
    gen=torch.Generator(device=device)
    # Ordered batch indices are drawn by the unchanged trainer. A private RNG
    # keeps augmentation deterministic across resume and independent of model RNG.
    seed=SETTINGS["augmentation_seed"] + int(idx[0])*2147483647 + int(idx[-1])*104729
    gen.manual_seed(seed)
    n=len(idx)
    def uniform(d):
        return torch.rand(n,d,device=device,generator=gen)
    obs=batch["obs"]
    for name in ("overhead","wrist"):
        geom=uniform(4)
        spatial=(geom[:,3:]<SETTINGS["spatial_probability"])
        shift=(2*geom[:,:2]-1)*SETTINGS["translation_px"]*spatial
        angle=(2*geom[:,2]-1)*SETTINGS["rotation_deg"]*spatial[:,0]
        factors=uniform(4)
        radius=geom.new_tensor([SETTINGS[key] for key in ("brightness","contrast","saturation")])
        factors=1+(2*factors[:,:3]-1)*radius*(factors[:,3:]<SETTINGS["color_probability"])
        points=batch["spatial"]["overhead_uv"] if name=="overhead" else None
        obs[name],points=spatial_warp(obs[name],shift,angle,points)
        obs[name]=color_jitter(obs[name],factors)
        if points is not None:
            batch["spatial"]["overhead_uv"]=points
    state=obs["agent_pos"].clone()
    noise=torch.randn(n,1,6,device=device,generator=gen)*math.radians(SETTINGS["joint_noise_std_deg"])
    clip=math.radians(SETTINGS["joint_noise_clip_deg"])
    state[:,:,:6]+=noise.clamp(-clip,clip)
    obs["agent_pos"]=state
    return batch

def local_check():
    rng=torch.Generator().manual_seed(6)
    h,w=192,288
    img=torch.zeros(2,8,3,h,w)
    img[:,:,0,95,143]=1.
    point=torch.tensor([[(143+.5)*.4-.5,(95+.5)*.4+32-.5]]).repeat(2,8,1,1)
    moved,uv=spatial_warp(img,torch.tensor([[5.,-4.],[0.,0.]]),torch.zeros(2),point)
    assert torch.allclose(uv[0]-point[0],torch.tensor([2.,-1.6]),atol=1e-5)
    assert moved[0,0,0].argmax()==(95-4)*w+143+5
    assert torch.equal(moved[:,0],moved[:,-1])
    obs=dict(overhead=img,wrist=torch.rand(2,1,3,128,128,generator=rng).repeat(1,8,1,1,1),agent_pos=torch.zeros(2,1,7))
    action=torch.randn(2,16,7,generator=rng)
    grip=torch.ones(2,8,dtype=torch.bool)
    def test_batch():
        return augment(dict(obs=dict(obs),action=action.clone(),spatial=dict(overhead_uv=point,grip_valid=grip)),torch.tensor([35,36]))
    before=torch.random.get_rng_state()
    a,b=test_batch(),test_batch()
    assert torch.equal(before,torch.random.get_rng_state())
    for k in obs:
        assert torch.equal(a["obs"][k],b["obs"][k])
        assert torch.isfinite(a["obs"][k]).all()
    assert torch.equal(a["action"],action) and torch.equal(a["spatial"]["grip_valid"],grip)
    assert torch.equal(a["obs"]["agent_pos"][:,:,6],obs["agent_pos"][:,:,6])
    assert 0<a["obs"]["agent_pos"][:,:,:6].abs().max()<=math.radians(.6)
    for k in ("overhead","wrist"):
        assert torch.equal(a["obs"][k][:,0],a["obs"][k][:,-1])
    print(json.dumps(dict(settings=SETTINGS,shared_camera_history=True,unchanged_command_and_grip_valid=True,
                          transformed_overhead_labels=True,untouched_global_rng=True,passed=True)))

def run(work,dest,mode,bounded=False):
    native=work/"offline_diagnostics/b1_native_roi_imagenet74_20261203"
    assert dest.resolve()!=native.resolve()
    for name in ("code","coverage.json","manifest.json","supervision.npz","ode_cache","pretrained.py","native_view.py","spatial74_policy.py"):
        link=dest/name
        if not link.exists():
            link.symlink_to(native/name)
        assert link.resolve()==(native/name).resolve()
    sys.path[:0]=[str(native),str(native.parent/"b1_spatial_ablation_20261121_2034")]
    original=importlib.import_module("train74")
    if bounded:
        from bounded_training import patch_training_frames
        sys.path.insert(0,str(native/"code"))
        patch_training_frames(importlib.import_module("train_task"))
    configure=original.configure
    def with_augmentation(*args):
        base,archived,frames,build=configure(*args)
        class AugmentedFrames(frames):
            def batch(self,idx):
                return augment(super().batch(idx),idx)
        def build_with_receipt(stats,config):
            config["observation_augmentation"]=SETTINGS
            model=build(stats,config)
            if bounded:
                from bounded_training import VISION_CHUNK, update_encoder
                config["training_memory"]=dict(image_cache="host_mmap",vision_checkpoint_chunk=VISION_CHUNK)
                update_encoder(model)
            return model
        return base,archived,AugmentedFrames,build_with_receipt
    original.configure=with_augmentation
    getattr(original,mode)(work,dest)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=("check","smoke","train"))
    ap.add_argument("--work",type=Path)
    ap.add_argument("--dest",type=Path)
    ap.add_argument("--bounded",action="store_true")
    a=ap.parse_args()
    if a.mode=="check":
        local_check()
    else:
        run(a.work,a.dest,a.mode,a.bounded)
