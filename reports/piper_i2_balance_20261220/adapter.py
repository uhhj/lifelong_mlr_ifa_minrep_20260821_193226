"""Offline inference with the original MLR+IFA decoder and untouched A23.
The adapter is deliberately outside the application; it only predicts from arrays.
"""
import torch
import numpy as np
from offline_adapter import ReplayAdapter,physical
from kinetic_input import embed
from observation import compute,GAINS
def transform(z,h,m):
    ref=m['sensor']
    mode=m['mode']
    if mode in GAINS:
        return compute(z,h.cpu().numpy(),mode,dict(constants=ref['constants'],projection=ref['matrix'].numpy()))
    return embed(z,h,mode,ref)
class Replay(ReplayAdapter):
    @torch.inference_mode()
    def predict_window(self,*args):
        jaw=self.first.predict_window(*args)
        self.trace=self.first.trace
        if not self.trace['ready']:return jaw
        self.graph.replay()
        self.conditioned=transform(self.embedding.cpu(),self.core.obs.cpu(),self.meta)
        raw=self.core.net.policy_head(self.conditioned.cuda())[0].tolist()
        q=np.asarray(self.trace['state_rows'][-1],np.float32)[:6].astype(float)
        d=physical(q,np.asarray(raw[:6])*self.units,self.meta)
        self.component=int(raw[-1])
        return (q+d).tolist()+[jaw[6]]
