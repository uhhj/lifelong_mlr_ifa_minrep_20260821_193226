"""Integrated inference candidate. Private worker only, no menu registration or actuation."""
from combined import *
from optical import Servo,fit
class Guided(Assist):
 def __init__(self,m):
    super().__init__(m)
    self.servo=Servo(*fit('train'))
 @torch.inference_mode()
 def predict_window(self,pixels,query,stamps,seq):
    p=super().predict_window(pixels,query,stamps,seq)
    tr=self.trace
    if tr.get('ready') and tr.get('sync_mix',0.):
        q=np.asarray(query['q'][:6],float)
        target=self.servo.update(q,np.asarray(p[:6]),tr['sync_mix'],self.m.vision.value)
        p=target.tolist()+[p[6]]
        ref=np.asarray(tr['state_rows'][-1],np.float32)[:6].astype(float)
        tr['point']=((target-ref)/self.m.units).tolist()+tr['point'][6:]
    return p
