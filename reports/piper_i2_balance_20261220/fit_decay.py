"""Use training-only low apertures and measured closure histories.
Keep optimizer budget, number of sampled contexts, and the held validation set fixed.
"""
from fit_transport import *
def cache():
    p=DEST/'easing_private.pt'
    assert sha(p)==result('easing')['cache']
    return load(p)
def extra_bank(sp):
    b=augmented.bank(sp)
    if sp=='train':
        for k,v in cache()['b'].items():b[k]=torch.cat([b[k],v])
    return b
def extra_z(sp,key):
    a=augmented.tokens(sp,key)
    return torch.cat([a,cache()['z']])if sp=='train'else a
contexts.post_z=railset.cache_z=extra_z
railset.load_bank=extra_bank
class Easing(ResponseLabels):
    def augment(self):
        super().augment()
        self.curved=numpy(self.b['variant'])>=50
        # Smooth positive and negative components of the historical response.
        t=self.inertial[7]
        self.magnitude=torch.sqrt(t.square()+.089**2)-.089
        self.mid=float(self.magnitude[self.realheld].mean())
    def draws(self,n):
        ids,seq=super().draws(n)
        ids[:,-46:]=resample(self.curved,n,46,11924)
        self.schedule['pools'][-1]=['closure_histories',int(self.curved.sum()),46]
        self.schedule['samples']=hash_arr(ids)
        return ids,seq
def decay_loss(head,b,ids,times,cfg):
    # Apply a drift label only in the training loss. Maintain two-sided pressure supervision.
    old=b.direction
    b.direction=old+cfg['boost']*(b.magnitude-b.mid)
    out=drift_loss(head,b,ids,times,cfg)
    b.direction=old
    return out
def option(mode,**kw):
    d=dict(scaled=1.2,center=1.31,depth_cost=11.4,pooled=.18,boost=.3,lag=0.,coast=.0,still=3.6,tails=.96)
    return transport(mode,**dict(d,**kw))
APLAN={
  'ease':option('localpose',pooled=0.,scaled=1.24,center=1.32),
  'level':option('spatial',scaled=1.14,center=1.23,lag=-.025,pooled=.23),
  'hinged':option('localpose',scaled=1.07,center=1.23,pooled=.28,boost=1.3,lag=-.044),
  'counter':option('spatial',scaled=1.18,center=1.27,pooled=.3,boost=.93,lag=-.09,plane=7.65,still=5.1),
  'driven':option('jointpose',surface='hybrid',scaled=1.3,center=1.25,pooled=.34,boost=1.26,lag=-.054),
  'stability':option('moment',scaled=1.3,center=1.36,pooled=.2,boost=1.6,lag=-.085,plane=7.45)}
ADEPS=TDEPS+['fit_decay.py','easing.py','easing.json']
if __name__=='__main__':train('decay_fit',APLAN,Easing,decay_loss,ADEPS)
