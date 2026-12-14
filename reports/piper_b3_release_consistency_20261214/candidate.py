"""Isolated offline predictor. No console registration or hardware I/O."""
from pathlib import Path
import json
import numpy as np
from wrist_approach.predictor import WristApproach
from i1_eef_ik import fk
from progress import Progress


class ReleasePredictor(WristApproach):
    def __init__(self, profile, *, device='cuda'):
        self.learned = json.loads(Path(__file__).with_name('fit.json').read_bytes())
        self.coef = np.array(self.learned['best']['coef'])
        self.progress = None
        super().__init__(profile,device=device)

    def reset_history(self):
        self.progress = None
        return super().reset_history()

    def predict_window(self, pixels, query, stamps, sequences):
        if query.get('reset_history') or query['execution'] != self.execution:
            self.progress = None
        result = super().predict_window(pixels, query, stamps, sequences)
        t = self.trace
        if not t['ready']:
            return result
        if t['grasp'].get('retry') or not self.handoff_pending:
            self.progress = None
        if not self.handoff_pending:
            return result
        if self.progress is None:
            self.progress = Progress(self.learned['centroids'],self.learned['axis'])
        xyz = fk(np.asarray(query['q'][:6],float))[0]
        sample = self.progress.observe(pixels[-1,0],xyz,stamps[-1])
        if t['policy_stage'] != 'post':
            return result
        raw = t['jaw_intent']
        prob = self.progress.predict(sample,self.coef,t['jaw_plan'],raw)
        # Two-class argmax. Both classes are reachable on each observation.
        release = bool(np.argmax([1.-prob,prob]))
        intent = ('RELEASE' if release else
                  (raw if raw in ('CLOSE','HOLD') else 'HOLD'))
        t.update(raw_jaw_intent=raw,jaw_intent=intent,release_score=prob)
        self.last_intent = intent
        self.post.close_history[-1] = not release
        result[6] = float(self.targets[0 if release else 1])
        if self.last_result is not None:
            self.last_result[6] = result[6]
        return result
