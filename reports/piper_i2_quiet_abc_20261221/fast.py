"""Local inference only. Values live for one call, except exact shared overlapping wrist pixels."""
from field import *
from eyes41 import points
from jointview_predictor import current_target,wrist
import handoff_predictor as hp, recovery41 as recovery,proposal41
from track41 import tracked_image
class Efficient(Sync):
 def __init__(self,profile):
    super().__init__(profile)
    self.inputs=self.first._input
    self.first._input=self.shared
    self.memo=None
 def shared(self):
    if self.memo is None:self.memo=self.inputs()
    return self.memo
 def reset_history(self):
    self.memo=None
    super().reset_history()
 @torch.inference_mode()
 def predict_window(self,pixels,query,stamps,sequences):
    self.memo=None
    try:
        return super().predict_window(pixels,query,stamps,sequences)
    finally:self.memo=None
def optimize():
 # In this dedicated, single-policy worker both routers use the same observation.
 # Keys contain object identity, so previews, sessions and new frames cannot alias.
 for key in ('causal_input','wrist','current_target'):
    def shared(fn):
        last=[None,None]
        def call(*args):
            if last[0] is not None and all(a is b for a,b in zip(last[0],args)):return last[1]
            last[:]=[args,fn(*args)]
            return last[1]
        return call
    if key=='causal_input':
        # The top view is a fresh ndarray slice even for an identical frame.
        def factory(fn):
            last=[None,None,None,None]
            def call(x,top,cp):
                if last[0] is x and last[1] is cp and np.array_equal(top,last[2]):return last[3]
                last[:]=[x,cp,top.copy(),fn(x,top,cp)]
                return last[3]
            return call
        hp.causal_input=recovery.causal_input=factory(hp.causal_input)
    else:
        def cached(fn):
            last=[None,None,None]
            def call(frame,*args):
                if last[0] is not None and all(a is b for a,b in zip(args,last[1])) and np.array_equal(frame,last[0]):
                    return last[2].copy()
                result=fn(frame,*args)
                last[:]=[frame.copy(),args,result.copy()]
                return result
            return call
        setattr(recovery,key,cached(getattr(hp,key)))
        setattr(hp,key,getattr(recovery,key))
 def memo(fn):
    prev={}
    def extract(pix,seq):
        now={};out=[]
        for s,f in zip(seq,pix):
            key=tuple(s)
            if key in prev and np.array_equal(prev[key][0],f):item=prev[key]
            else:item=(f.copy(),fn(f))
            now[key]=item;out.append(item[1])
        prev.clear();prev.update(now)
        return np.stack(out)
    return extract
 proposal41.extract=memo(points)
if __name__=='__main__':
 init();optimize();m=Efficient(cfg)
 for i in list(map(int,sys.argv[1:]))or [5,6,1,2,7,4,3]:
    r=run(m,'B',i)
    assert r['arm_error']<2e-6 and r['jaw_diff']==0
