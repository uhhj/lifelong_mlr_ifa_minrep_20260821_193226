"""Fresh feedback anchoring during a retry. Keep the original first approach and post-grasp ODE."""
import numpy as np
from grasp import GraspPredictor,relative,solve

class RetryPredictor(GraspPredictor):
    def _discard_plan(self):
        super()._discard_plan()
        self.returning=False

    def predict_window(self,pixels,query,stamps,sequences):
        was_returning=self.returning
        target=super().predict_window(pixels,query,stamps,sequences)
        t=self.trace
        if not t['ready']:return target
        if t['grasp'].get('phase_preserved'):
            self.returning=was_returning
        if t['grasp'].get('retry'):
            self.returning=True
        if t['policy_stage']=='post':
            self.returning=False
        if self.returning:
            # Convert the J35 absolute prefix to its average one-observation
            # displacement. Replay the increment in the current tool frame.
            # The original chunk remains intact for the next prefix estimate.
            offset=t['offset']
            pose=relative(np.array(t['anchor'][:6]),np.array(target[:6])[None])
            step=pose/float(offset+1)
            joint=solve(np.asarray(query['q'][:6]),step)[0]
            target=joint.tolist()+[target[6]]
            if query['mode_at_query']=='execute':self.last_result=np.array(target)
            t['grasp']['observed_anchor']=True
        return target
