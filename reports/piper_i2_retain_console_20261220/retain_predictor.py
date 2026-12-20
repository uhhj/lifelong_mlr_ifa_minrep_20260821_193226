"""I2 approach and pull on one MLR+IFA observation, with A23-Retain. Inference only."""
import copy
import numpy as np
import torch
from catalog import WORK, digest
from sustain_predictor import Sustain, geometry, physical


class RetainJaw(torch.nn.Module):
    def __init__(self, parent, residual):
        super().__init__()
        self.parent = parent
        self.residual = residual

    def forward(self, x, stage, t, state):
        _, route, raw = self.parent(x, stage, t, state)
        return self.residual(x, stage, t, state, route, raw)


class Retain(Sustain):
    @torch.inference_mode()
    def __init__(self, profile):
        super().__init__(profile)
        a, b = profile['approach'], profile['retain_step']
        for entry in (a, b):
            if digest(WORK / entry['path']) != entry['sha256']:
                raise ValueError('I2 权重摘要不一致 ' + entry['model'])
        ck = torch.load(WORK / a['path'], weights_only=True, map_location='cpu', mmap=True)
        self.approach = copy.deepcopy(self.core.net.policy_head)
        self.approach.head.load_state_dict(
            {k[12:]: v for k,v in ck['decoder'].items() if k.startswith('policy_head.')}, strict=True)
        self.approach.requires_grad_(False).eval()
        delta = torch.jit.load(str(WORK / b['path']), map_location='cuda').eval()
        self.first.net = RetainJaw(self.first.net, delta).eval()
        self.first.name = 'A23-Retain15'
        self.first._capture()
        self.reset_history()

    def reset_history(self):
        super().reset_history()
        self.transferred = False

    @torch.inference_mode()
    def predict_window(self, pixels, query, stamps, sequences):
        if self.first.session != query['execution']:
            self.transferred = False
        jaw = self.first.predict_window(pixels, query, stamps, sequences)
        self.trace = self.first.trace
        if not self.trace['ready']:
            return jaw
        # Match the exported policy. Commit the Retain memory only once, and
        # use Sustain from the first predicted handle closure, including that frame.
        handoff = not self.transferred and jaw[6] == 5.
        self.transferred = self.transferred or handoff
        self.trace.update(arm_handoff=handoff, retain_epoch=15, jaw_parent_epoch=13)
        if not self.transferred:
            q = np.asarray(self.trace['state_rows'][-1], np.float32)[:6].astype(float)
            raw = self.approach(self.core.latent)[0].tolist()
            self.trace.update(arm_model='steady', arm_step=1440, component=int(raw[-1]),
                              point=raw[:6] + self.trace['point'][6:])
            return (q + np.asarray(raw[:6])*self.units).tolist() + [jaw[6]]
        self.graph.replay()
        h = self.core.obs.cpu().numpy().astype(float)
        x = geometry(h, self.sensor['constants'], (12.7, 3.76, 1.02, 10.))
        z = self.embedding.cpu()
        self.conditioned = z + torch.as_tensor(x @ self.matrix[:x.shape[1]], dtype=z.dtype)
        raw = self.core.net.policy_head(self.conditioned.cuda())[0].tolist()
        q = np.asarray(self.trace['state_rows'][-1], np.float32)[:6].astype(float)
        delta = physical(q, np.asarray(raw[:6])*self.units, self.meta)
        # Keep the original jaw source and log the arm coordinates actually used.
        self.trace.update(arm_model='sustain', arm_step=self.meta['updates'],
                          component=int(raw[-1]), arm_aligned_point=raw[:6],
                          point=(delta/self.units).tolist()+self.trace['point'][6:])
        return (q + delta).tolist() + [jaw[6]]
