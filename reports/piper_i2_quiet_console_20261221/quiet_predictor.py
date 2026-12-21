"""Frozen four-stage predictor with the trained Quiet 2100 residual and jaw decisions."""
import sys
import numpy as np
import torch
from handoff_predictor import Handoff, WORK
class Quiet(Handoff):
    @torch.inference_mode()
    def __init__(self,profile):
        super().__init__(profile)
        paths=sys.path[:]
        try:
            sys.path.insert(0,str((WORK/profile['quiet']['path']).parent))
            from release5 import Place
            self.place=Place()
        finally:
            sys.path[:]=paths

    def reset_history(self):
        super().reset_history()
        if hasattr(self,'place'):
            self.place.reset()

    @torch.inference_mode()
    def predict_window(self,pixels,query,stamps,sequences):
        raw=super().predict_window(pixels,query,stamps,sequences)
        tr=self.trace
        if not tr['ready']:
            return raw
        x=self.first._input()[0][0].reshape(1,-1).detach().cpu().numpy()
        u=self.place.step(raw,pixels[-1,1],x,tr.get('pick4_parent_target',raw[:6]),tr['jaw_logits'],
                          tr['pick4_active'],tr.get('pick4_blend',0.),query['q'])
        prob=self.place.prob
        tr.update(quiet_step=2100,quiet_active=bool(self.place.active),quiet_parent_arm=tr['arm_model'],
                  quiet_parent_stage=tr['m6_stage'],quiet_parent_goal=raw[6],
                  quiet_prob=None if prob is None else prob.tolist())
        if self.place.active:
            tr['point']=((u[:6]-x[0,-7:-1].astype(float))/self.units).tolist()+tr['point'][6:]
        if prob is not None:
            tr.update(arm_model='quiet',arm_step=2100,policy_stage='MLR+IFA I2 Quiet 2100',
                      m6_stage={30:5,55:6,5:7}[int(u[6])],jaw_goal_mm=float(u[6]),quiet_class=int(self.place.c))
        return u.tolist()
