"""Restore the original E03 post-contact path, keep retry, use a wrist-conditioned approach."""
from pathlib import Path
import numpy as np
from b3_retry15.transfer import RetryPredictor
from b3_retry15.grasp import relative,solve
from .visual import shift

class WristApproach(RetryPredictor):
    def __init__(self,profile,*,device='cuda'):
        self.wrist_fit=None
        super().__init__(profile,device=device,geometry=False,retry=True)
        self.wrist_fit=dict(np.load(Path(__file__).with_name('wrist.npz'),allow_pickle=False))

    def _rollout(self,images,feedback,anchor):
        block=super()._rollout(images,feedback,anchor)
        if self.wrist_fit is None or self.in_post:
            return block
        # Same scheduler, jaws, rotations and retry anchor. Translate in the current tool frame.
        delta=shift(images[0,:,1],self.wrist_fit)
        q=np.asarray(feedback[:6])
        pose=relative(q,block[:,:6])
        pose[:,:3]+=delta
        out=block.copy()
        out[:,:6]=solve(q,pose)
        self.diagnostics['wrist_delta_mm']=np.round(delta[-1],3).tolist()
        return out
