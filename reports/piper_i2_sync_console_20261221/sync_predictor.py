"""Sync inference for one I2 profile. Raw feedback and actual commands stay independent."""
import sys
import torch
from quiet_predictor import Quiet,WORK
class Sync:
    @torch.inference_mode()
    def __init__(self,profile):
        self.parent=Quiet(profile)
        paths=sys.path[:]
        try:
            sys.path.insert(0,str((WORK/profile['sync']['path']).parent))
            from sync41 import Synced
            from sensor41 import WidthHistory
            self.decoder=WidthHistory
            self.model=Synced(self.parent)
        finally:
            sys.path[:]=paths
    def __getattr__(self,name):
        return getattr(self.parent,name)
    def reset_history(self):
        self.model.reset()
    @torch.inference_mode()
    def predict_window(self,pixels,query,stamps,sequences):
        meta=query.get('state_feedback_ns')
        fixes=[]
        if query.get('sync_motor') and meta and len(meta)==len(stamps) and all(query['state_rows']):
            h=self.decoder()
            for row in query['sync_motor']:
                if row[0]<=meta[-1]['gripper_ns']:h.ingest(row)
            query,fixes=h.frame(query,stamps,meta)
        p,m=self.model.forward(pixels,query,stamps,sequences)
        tr=self.parent.trace
        if m is None:return p
        arm=m['motion']
        tr.update(quiet_step=2100,quiet_active=bool(self.model.place.active),quiet_prob=m['prob'],
            sync=True,sync_mix=float(m['mix']),sync_reconciled=m['reconciled'],sync_repairs=len(fixes),
            sync_motor_rows=len(query.get('sync_motor',[])),sync_error=query.get('sync_error'),
            pick4_active=bool(m['used']),handoff_mode=str(m['mode']),arm_model=arm,
            arm_step=dict(align=1050,quiet=2100,steady=1440,jointview=900,release_bridge=1000,settle_held=1560).get(arm,tr['arm_step']),
            m6_stage=int(m['m6']),jaw_goal_mm=float(m['mm']),policy_stage='MLR+IFA I2 Quiet 2100 + Sync / '+arm)
        x=self.first._input()[0][0].reshape(-1).detach().cpu().numpy()
        tr['point']=((p[:6]-x[-7:-1].astype(float))/self.units).tolist()+tr['point'][6:]
        return p.tolist()
