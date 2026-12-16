"""Read the frozen joint-delta pretraining policy on the console's real camera window."""
from collections import deque
import json
from pathlib import Path
import sys

import numpy as np
import torch

from catalog import WORK, digest
from i1_policy import I1Predictor, HISTORY, PIXELS
from b3_state5_policy import align_states


class _PointHead(torch.nn.Module):
    """Same mixture parameters and modal mean as the validation decoder."""
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, features):
        # Match the FP32 head's validation GEMM layout using only this observation.
        means, _, raw = self.head.forward_fn(features.expand(10,-1).contiguous())
        logits = raw - raw.logsumexp(dim=-1, keepdim=True)
        component = logits.argmax(1)
        mode = means.gather(1, component[:,None,None].expand(-1,1,7)).squeeze(1)
        return torch.cat((mode,component.float()[:,None]),dim=1)[:1]


class _ConstantText(torch.nn.Module):
    """The three language embeddings depend only on this checkpoint."""
    def __init__(self, net):
        super().__init__()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            self.output = net.text(input_ids=net.ids, attention_mask=net.attention)

    def forward(self, input_ids, attention_mask):
        return self.output


class MLRPredictor:
    needs_window_feedback = True
    prepare_views = staticmethod(I1Predictor.prepare_views)

    def __init__(self, profile):
        cp = WORK / profile["checkpoint"]
        folder = cp.parent
        if digest(cp) != profile["sha256"] or digest(folder / "run_config.json") != profile["config_sha256"]:
            raise ValueError("MLR+IFA 权重或训练配置与验证记录不一致")
        cfg = json.loads((folder / "run_config.json").read_bytes())
        idx = cfg["input"]["names"].index(profile["task"])
        if idx != profile["task_index"] or cfg["input"]["commands"][idx] != profile["instruction"]:
            raise ValueError("MLR+IFA 任务指令与训练索引不匹配")
        for name in ("inputs.py", "frozen.py", "samples.py", "repo_parts.py", "pi_policy.py"):
            if digest(folder / name) != cfg["implementation"][name]:
                raise ValueError(f"训练代码摘要不一致 {name}")
        prev = sys.path[:]
        try:
            sys.path.insert(0, str(folder))
            from pi_policy import Policy, seed
            from inputs import ROOT, TASKS
        finally:
            sys.path[:] = prev
        if ROOT != folder or TASKS[idx] != profile["instruction"]:
            raise ValueError("MLR+IFA 加载目录或任务顺序不匹配")
        seed(cfg["seed"])
        ck = torch.load(cp, weights_only=True, map_location="cpu", mmap=True)
        if (ck["cfg"] != cfg or ck["epoch_index"] + 1 != profile["epoch"] or
                ck["updates"] != profile["updates"]):
            raise ValueError("MLR+IFA 训练轮次与已验证权重不匹配")
        net = Policy(cfg, checkpoint=False).cuda().eval()
        learnable = {n:p for n,p in net.named_parameters() if p.requires_grad}
        if learnable.keys() != ck["params"].keys():
            raise ValueError("MLR+IFA 权重结构不匹配")
        with torch.no_grad():
            for name, dest in learnable.items():
                dest.copy_(ck["params"][name])
        self.net = net
        self.tag = torch.tensor([idx], device="cuda", dtype=torch.long)
        self.units = np.asarray(cfg["input"]["action_units"], dtype=np.float32).astype(np.float64)
        self.task = profile["task"]
        self.history = deque(maxlen=HISTORY)
        self.reset_history()
        self._prepare_step()

    @torch.inference_mode()
    def _prepare_step(self):
        # Capture only inference. Each replay supplies all eight images per view and all states.
        self.net.text = _ConstantText(self.net)
        self.net.policy_head = _PointHead(self.net.policy_head)
        self.net.eval()
        self.rgb = torch.zeros((1,HISTORY,2,3,144,192), device='cuda', dtype=torch.uint8)
        self.obs = torch.zeros((1,HISTORY,7), device='cuda')
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.net(self.rgb, self.obs, self.tag)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.values = self.net(self.rgb, self.obs, self.tag)
        self.graph.replay()
        torch.cuda.synchronize()

    def reset_history(self):
        self.history.clear()
        self.trace = {"ready":False}

    @torch.inference_mode()
    def predict_window(self, pixels, query, stamps, sequences):
        n = len(stamps)
        self.reset_history()
        if not 0 < n <= HISTORY or len(sequences) != n or pixels.shape != (n,*PIXELS):
            raise ValueError("MLR+IFA 双相机历史尺寸不匹配")
        self.history.extend(stamps)
        if n != HISTORY:
            self.trace.update(history=n, solve_reason="waiting_for_history")
            return list(query["q"])
        rows, missing = align_states(stamps, query["state_rows"])
        # Training q is [rad x 6, m], targets are increments in [rad x 6, mm].
        state = rows.copy()
        state[:,6] *= .001
        rgb = np.ascontiguousarray(pixels.transpose(0,1,4,2,3))
        self.rgb[0].copy_(torch.from_numpy(rgb))
        self.obs[0].copy_(torch.from_numpy(state))
        self.graph.replay()
        values = self.values[0].cpu().numpy()
        point = values[:7].astype(float)
        target = rows[-1].astype(float) + self.units * point
        if not np.isfinite(target).all():
            raise ValueError("MLR+IFA 预测包含非有限值")
        self.trace = dict(ready=True, task=self.task, chunk_stamp=stamps[-1], offset=0, advance=1,
                          recomputed=True, solve_reason="single_step_joint_delta",
                          component=int(values[7]), point=point.tolist(), history=n,
                          state_rows=rows.tolist(), missing_state_indices=missing,
                          state_feedback_ns=query.get("state_feedback_ns"))
        return target.tolist()
