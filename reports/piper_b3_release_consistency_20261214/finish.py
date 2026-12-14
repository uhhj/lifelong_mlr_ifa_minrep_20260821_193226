"""B3 offline candidate using learned release timing plus observed retreat tails."""
import numpy as np
from pathlib import Path
from candidate import ReleasePredictor
from retreat import direction_features, forecast, blend
from b3_retry15.grasp import relative, solve, fk


class FinishPredictor(ReleasePredictor):
    def __init__(self,profile,*,device='cuda'):
        self.bank=None
        self.origin=None
        self.low=None
        super().__init__(profile,device=device)
        self.bank=dict(np.load(Path(__file__).with_name('retreat.npz'),allow_pickle=False))

    def reset_history(self):
        self.origin=self.low=None
        super().reset_history()

    def predict_window(self,pixels,query,stamps,sequences):
        result=super().predict_window(pixels,query,stamps,sequences)
        if self.progress is None:
            self.origin=self.low=None
        else:
            q=query['q']
            self.low=q[6] if self.low is None else min(q[6],self.low)
            if self.last_intent=='RELEASE':
                if self.origin is None:
                    self.origin=fk(np.asarray(q[:6],float))[0]
            else:
                self.origin=None
        return result

    def _rollout(self,images,feedback,anchor):
        raw=super()._rollout(images,feedback,anchor)
        if not self.in_post or self.origin is None or self.bank is None or self.progress is None:
            return raw
        q=np.asarray(feedback[:6],float)
        pos,rot=fk(q)
        width=feedback[6]
        x=direction_features(self.origin,pos,width,self.bank['axes'])
        y=forecast(x,self.bank)
        # Smoothly retain the original extrapolation away from demonstrated states.
        nearest=np.min(((self.bank['x']-x)**2).sum(-1))
        support=np.exp(-.5*nearest/float(self.bank['sigma'])**2)
        # Equal prior for E03 and the demonstration estimate at full support.
        alpha=.5*blend(width,self.low,self.targets[0],self.progress.mass)*support
        pose=relative(q,raw[:,:6])
        reference=solve(q,pose)
        pose[:,:3]+=alpha*(y@rot-pose[:,:3])
        out=raw.copy()
        out[:,:6]+=solve(q,pose)-reference
        self.diagnostics['retreat_weight']=float(alpha)
        return out
