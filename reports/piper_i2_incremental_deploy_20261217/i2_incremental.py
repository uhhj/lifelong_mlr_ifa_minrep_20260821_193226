"""E10 frozen PiPER encoder plus an incremental decoder. No device access."""
from collections import deque
import sys,json
import numpy as np
import torch
from catalog import WORK,digest
from mlr_ifa_policy import MLRPredictor,HISTORY
import i2_cube_m3 as cube
from i2_m6 import repair

class Core(MLRPredictor):
    def __init__(self,p):
        cfg7=p['incremental_i2']
        base=WORK/cfg7['base']
        path=WORK/p['checkpoint']
        root=base.parent
        cfg=json.loads((root/'run_config.json').read_bytes())
        if (digest(path)!=p['sha256'] or digest(base)!=cfg7['parent'] or
                digest(root/'run_config.json')!=p['config_sha256']):
            raise ValueError('I2 增量权重或 E10 前端与回放记录不一致')
        for name in ('inputs.py','frozen.py','samples.py','repo_parts.py','pi_policy.py'):
            if digest(root/name)!=cfg['implementation'][name]:
                raise ValueError('E10 文件摘要不一致 '+name)
        prev=sys.path[:]
        try:
            sys.path.insert(0,str(root))
            import pi_policy as pp
            from inputs import TASKS,ROOT
        finally:
            sys.path[:]=prev
        a=torch.load(base,weights_only=True,map_location='cpu',mmap=True)
        b=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
        if (ROOT!=root or a['cfg']!=cfg or a['epoch_index']!=9 or a['updates']!=26960 or
                b['task']!=p['task'] or b['parent']!=cfg7['parent'] or b['prompt']!=p['instruction']
                or b['epoch']!=p['epoch'] or b['updates']!=p['updates']
                or b['action_units']!=cfg['input']['action_units'] or p['task_index']!=len(TASKS)):
            raise ValueError('I2 任务、轮次或动作尺度不匹配')
        pp.seed(cfg['seed'])
        previous=pp.TASKS
        try:
            pp.TASKS=TASKS+[b['prompt']]
            net=pp.Policy(cfg,checkpoint=False)
        finally:
            pp.TASKS=previous
        params={k:v for k,v in net.named_parameters() if v.requires_grad}
        decoder={k for k in params if k.startswith(('temporal_transformer.','policy_head.'))}
        if set(params)!=set(a['params']) or decoder!=set(b['decoder']):
            raise ValueError('I2 网络结构与增量训练不一致')
        with torch.no_grad():
            for k,v in params.items():
                v.copy_((b['decoder'] if k in decoder else a['params'])[k])
        self.net=net.requires_grad_(False).cuda().eval()
        self.tag=torch.tensor([p['task_index']],device='cuda',dtype=torch.long)
        self.units=np.asarray(b['action_units'],dtype=np.float32).astype(float)
        self.task=p['task']
        self.history=deque(maxlen=HISTORY)
        self.reset_history()
        # Match BF16 feature export (96 pairs) at the projection layer only.
        projection=self.net.image_proj
        projection.register_forward_pre_hook(lambda module,args:(args[0].repeat(12,1),))
        projection.register_forward_hook(lambda module,args,out:out[:16])
        # Use 32 rows for the temporal GEMM to reproduce the validation mode
        # selection while reducing work relative to the 128-row reference.
        # Each row is a copy of the same current window. No waiting or averaging.
        decoder=self.net.temporal_transformer
        decoder.register_forward_pre_hook(lambda module,args:(args[0].expand(32,-1,-1).contiguous(),))
        decoder.register_forward_hook(lambda module,args,out:out[:1])
        self._prepare_step()

class I2Incremental:
    needs_window_feedback=True
    prepare_views=staticmethod(MLRPredictor.prepare_views)
    def __init__(self,p):
        self.core=Core(p)
        self.history=self.core.history
        self.epoch=p['epoch']
        self.phase=cube.Candidate(WORK/p['cube_m3']['path'])
        self.reset_history()
    def reset_history(self):
        self.core.reset_history()
        self.trace=self.core.trace
        self.phase.reset()
        self.session=None
    @torch.inference_mode()
    def predict_window(self,pixels,query,stamps,sequences):
        if query['execution']!=self.session:
            self.reset_history()
            self.session=query['execution']
        y=self.core.predict_window(pixels,query,stamps,sequences)
        self.trace=self.core.trace
        if not self.trace['ready']:return y
        # Reuse only the existing I2 stage outputs for the physical 5 / 30 split.
        # Neither the ODE arm predictions nor its open/close classifier are used.
        h=self.phase
        src=pixels.transpose(0,1,4,2,3)
        if h.uv is None:
            pts=np.array([cube.top(v[0]) for v in src])
            seen=pts[np.isfinite(pts).all(1)]
            h.uv=np.median(seen,axis=0) if len(seen) else h.norm['uv']
        goal=(cube.design(h.uv[None])@h.norm['beta'])[0]
        rows=repair(np.asarray(self.trace['state_rows'],np.float32))
        v=cube.features(src,rows,goal,h.history)
        features=torch.as_tensor((v-h.norm['center'])/h.norm['scale'],dtype=torch.float32)
        stage=int(h.head(features)[8:17].argmax())
        h.history.append(y[6]<50.)
        self.trace.update(policy_stage='MLR+IFA I2',incremental_epoch=self.epoch,
                          m6_stage=stage,m5_weight=0.)
        return y
