"""I2 E15+A23. Reuse only exact per-camera pixels in adjacent windows. Inference only, no hardware."""
from types import SimpleNamespace

import numpy as np
import torch

from catalog import WORK,digest
import i2_incremental as inc
from i2_incremental import cube,repair
from mlr_ifa_policy import _PointHead, _ConstantText


class _FrameEncoder(torch.nn.Module):
    """Encode new camera images and restore the complete time-major order."""
    def __init__(self, vision):
        super().__init__()
        self.vision = vision
        self.register_buffer('indices', torch.zeros(32, device='cuda', dtype=torch.long))
        self.register_buffer('bank', torch.zeros((32, 768), device='cuda'))
        self.batch = 16

    def forward(self, pixel_values):
        x = pixel_values.index_select(0, self.indices[:self.batch])
        new = self.vision(pixel_values=x).pooler_output
        self.bank[16:16+self.batch].copy_(new)
        current = self.bank.index_select(0, self.indices[16:])
        self.bank[:16].copy_(current)
        return SimpleNamespace(pooler_output=current)


class E15(inc.Core):
    @torch.inference_mode()
    def _prepare_step(self):
        net = self.net
        net.text = _ConstantText(net)
        net.policy_head = _PointHead(net.policy_head)
        # The original autocast converts these frozen parameters to BF16 on
        # every pass. Prepack them in memory only. Keep all other dtypes.
        for layer in net.vision.modules():
            if isinstance(layer, torch.nn.Linear):
                layer.bfloat16()
        net.vision = _FrameEncoder(net.vision)
        net.eval()
        self.rgb = torch.zeros((1, 8, 2, 3, 144, 192), device='cuda', dtype=torch.uint8)
        self.obs = torch.zeros((1, 8, 7), device='cuda')
        self.visual = torch.zeros((1, 8, 1024), device='cuda')
        self.latent = torch.zeros((1, 512), device='cuda')
        self.values = torch.zeros((1, 8), device='cuda')
        self.schedule = torch.zeros(32, dtype=torch.long, pin_memory=True)
        self.graphs = {}
        self.clear_frames()

        def before(module, args):
            self.visual.copy_(args[0].view(1, 8, 4, 512)[:, :, 1:3].flatten(2))

        def after(module, args, out):
            self.latent.copy_(out[:, -4])

        a = net.temporal_transformer.register_forward_pre_hook(before, prepend=True)
        b = net.temporal_transformer.register_forward_hook(after)
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            # Only batch sizes that matched the 16-image reference. Any extra
            # rows are discarded before the projection and never enter history.
            for n in (2, 4, 8, 16):
                net.vision.batch = n
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self.values.copy_(net(self.rgb, self.obs, self.tag))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self.values.copy_(net(self.rgb, self.obs, self.tag))
                self.graphs[n] = graph
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = self.graphs[16]
            self.graph.replay()
            torch.cuda.synchronize()
        finally:
            a.remove()
            b.remove()

    def clear_frames(self):
        self.previous_frames = {}

    @torch.inference_mode()
    def predict_window(self, pixels, query, stamps, sequences):
        if len(stamps) != 8 or len(sequences) != 8 or pixels.shape != (8, 2, 144, 192, 3):
            self.clear_frames()
            return super().predict_window(pixels, query, stamps, sequences)
        previous, current = self.previous_frames, {}
        self.clear_frames()
        route = self.schedule.numpy()
        route.fill(0)
        n = 0
        for t, pair in enumerate(sequences):
            for view in (0, 1):
                i = t * 2 + view
                im = pixels[t, view]
                key = (view, pair[view] if isinstance(pair, (tuple, list)) else pair)
                old = previous.get(key)
                if old is not None and np.array_equal(im, old[1]):
                    route[16+i] = old[0]
                    current[key] = (i, old[1])
                else:
                    route[n] = i
                    route[16+i] = 16 + n
                    current[key] = (i, im.copy())
                    n += 1
        size = next(k for k in self.graphs if k >= n)
        self.graph = self.graphs[size]
        self.net.vision.indices.copy_(self.schedule, non_blocking=True)
        target = super().predict_window(pixels, query, stamps, sequences)
        self.previous_frames = current
        return target


def sight(src):
    f=src[[7,0,1,2],1,:,48:,24:168].astype('float32')
    r,g,b=f.reshape(4,3,16,6,24,6).mean((3,5)).transpose(1,0,2,3)
    a=np.stack([((r+g+b)/3-110.)/65.,(r-b)/22.],axis=1)
    return np.concatenate([a[0],a[0]-a[1:].mean(axis=0)],0).reshape(-1)

class I2Ready:
    needs_window_feedback=True
    prepare_views=staticmethod(inc.MLRPredictor.prepare_views)
    def __init__(self,profile):
        self.core=E15(profile)
        self.history=self.core.history
        self.phase=cube.Candidate(WORK/profile['cube_m3']['path'])
        cfg=profile['jaw_step']
        path=WORK/cfg['path']
        if digest(path)!=cfg['sha256']:raise ValueError('I2 分类头文件摘要不一致')
        self.name=cfg['model']
        self.net=torch.jit.load(str(path),map_location='cuda').eval()
        self.memory=torch.zeros((1,52),device='cuda')
        self.features=torch.zeros((1,1536+149+1),device='cuda')
        self.reset_history()
        self._capture()
    def _input(self):
        v=self.core.visual
        stage=self.features[:,1536:-1]
        x=torch.cat([self.features[:,:1536],stage[:,:6],self.core.latent,v[:,-1],
                     v[:,-1]-v[:,:3].mean(1),self.core.obs.flatten(1)],1)
        return x,stage,self.features[:,-1],self.memory
    def _predict(self):
        z,p,prob=self.net(*self._input())
        return z,torch.cat((z[:,:1],p[:,None].float(),prob),1)
    @torch.inference_mode()
    def _capture(self):
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.jit.optimized_execution(False):
            with torch.cuda.stream(stream):
                for _ in range(4):self._predict()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.outputs=self._predict()
        self.graph.replay()
        torch.cuda.synchronize()
    def reset_history(self):
        self.core.reset_history()
        self.core.clear_frames()
        self.trace=self.core.trace
        self.phase.reset()
        self.session=None
        self.origin=None
        self.memory.zero_()
        self.memory[:,0].fill_(2)
    @torch.inference_mode()
    def predict_window(self,pixels,query,stamps,sequences):
        execution=query['execution']
        if execution!=self.session:
            self.reset_history()
            self.session=execution
        y=self.core.predict_window(pixels,query,stamps,sequences)
        self.trace=self.core.trace
        if not self.trace['ready']:return y
        src=pixels.transpose(0,1,4,2,3)
        h=self.phase
        if self.origin is None:
            self.origin=stamps[-1]
            pts=np.stack([cube.top(v[0])for v in src])
            seen=pts[np.isfinite(pts).all(1)]
            h.uv=np.median(seen,axis=0)if len(seen)else h.norm['uv']
        goal=(cube.design(h.uv[None])@h.norm['beta'])[0]
        rows=repair(np.asarray(self.trace['state_rows'],np.float32))
        # History terms are inserted once inside the traced head.
        v=cube.features(src,rows,goal,[])
        f=(v-h.norm['center'])/h.norm['scale']
        now=(stamps[-1]-self.origin)/1.e9
        extra=np.concatenate([sight(src),f,[now]]).astype('f')
        self.features[0].copy_(torch.from_numpy(extra))
        self.graph.replay()
        self.memory.copy_(self.outputs[0])
        code,stage,*logits=self.outputs[1][0].tolist()
        width=(5.,30.,55.)[int(code)]
        self.trace.update(policy_stage='MLR+IFA I2 '+self.name,incremental_epoch=15,
               m6_stage=int(stage),m5_weight=0.,jaw_source_mm=float(y[6]),
               jaw_logits=logits,jaw_goal_mm=width)
        return y[:6]+[width]
