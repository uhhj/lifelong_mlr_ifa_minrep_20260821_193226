"""Feed native-ROI and wrist observations to the independently trained 74-episode EMA."""
from collections import deque
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from catalog import WORK, digest
from ode_live import B1Predictor, prepare_views

NATIVE = WORK/"offline_diagnostics/b1_native_roi_imagenet74_20261203"
WEIGHT = "7b2fce40e834100b785d8372d0ffac89a4f16f19f21a0b761adce03926488ce3"

class NativeSix(B1Predictor):
    acknowledged_axes=6

    def __init__(self, profile):
        if profile["sha256"]!=WEIGHT or digest(WORK/profile["checkpoint"])!=WEIGHT:
            raise ValueError("native ROI EMA 权重校验失败")
        for path,h in (("spatial74_policy.py","0ba7458286529aeabb41558abc864d61750cf6b389d9ef66bffcd3af07bc8795"),
                       ("native_view.py","b89fee6a1ed92951a26b67b3433fbd4bc2178c9f2c962847879f8dcb43527e39"),
                       ("pretrained.py","8283ee2ded21dd3b30101962611d2057473cb4d9f6c0fdf0d975f2b36c40e31c"),
                       ("code/ode_policy_adapter.py","6eb8d8c2972266c7cb2ee7d93bdbca76303e4ccc8e50754d834d34e76432cb21")):
            if digest(NATIVE/path)!=h: raise ValueError("训练代码摘要不符："+path)
        sys.path[:0]=[str(NATIVE),str(NATIVE/"code"),str(WORK/"offline_diagnostics/b1_ode_lerobot_20261123/code/reference")]
        from spatial74_policy import build_spatial_policy
        from native_view import overhead_chw
        self.overhead_chw=overhead_chw
        saved=torch.load(WORK/profile["checkpoint"],map_location="cpu",weights_only=True)
        if (saved["epoch"],saved["global_step"],saved["manifest_sha256"])!=(50,25200,profile["manifest"]):
            raise ValueError("训练版本不一致")
        self.model=build_spatial_policy(saved["stats"],saved["config"])
        self.model.load_state_dict(saved["ema"],strict=True)
        self.model.cuda().eval()
        self.history=deque(maxlen=8)
        self.chunk=self.execution=self.last_result=self.trace=None
        self.last_stamp=0
        zero=np.zeros((480,640,3),np.uint8)
        q=np.zeros(7,np.float32)
        self.history.extend([(self.prepare_views([zero,zero]),q)]*8)
        self.plan(q)
        self.history.clear()

    def prepare_views(self, images):
        # Pack lossless model inputs into one RGB frame for the existing async archive.
        canvas=np.zeros((192,416,3),np.uint8)
        canvas[:,:288]=self.overhead_chw(images[0]).transpose(1,2,0)
        canvas[:128,288:]=prepare_views(images)[1]
        return canvas

    @torch.inference_mode()
    def plan(self, anchor):
        pixels=np.stack([p for p,_ in self.history])
        def tensor(x):
            return torch.from_numpy(np.ascontiguousarray(x)).permute(0,3,1,2).unsqueeze(0).cuda().float().div_(255)
        q=torch.from_numpy(np.stack([v for _,v in self.history]))[None].cuda()
        obs={"overhead":tensor(pixels[:,:,:288]),"wrist":tensor(pixels[:,:128,288:]),"agent_pos":q}
        anchor_state=q[:,-1]
        out=self.model.predict_action(obs,a0=anchor_state,eps=torch.zeros_like(anchor_state))["action"][0].cpu().numpy()
        if out.shape!=(8,7) or not np.isfinite(out).all(): raise ValueError("无效八步 ODE 输出")
        return out
