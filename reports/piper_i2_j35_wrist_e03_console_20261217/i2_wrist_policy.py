"""I2 J35 wrist alignment, then the I2 J-P0 trunk with E03 heads."""
from collections import deque
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from catalog import WORK, digest
from i1_eef_ik import solve
from wrist_approach.visual import shift
from i1_policy import HISTORY, I1Predictor

INTENTS = ("OPEN", "CLOSE", "HOLD", "RELEASE")


def load_model(profile, device):
    work = Path(WORK)
    root = work.parent / "offline_diagnostics/i2_ode_wrist_20261216"
    checkpoint = work / profile["checkpoint"]
    meta = work / profile["dataset"] / "metadata.json"
    for path, expected in [(checkpoint, profile["sha256"]), (meta, profile["metadata_sha256"]),
                           *[(root / name, value) for name, value in profile["inference_sources"].items()]]:
        if digest(path) != expected:
            raise ValueError(f"I2 文件指纹不匹配 {path.name}")

    # Use the original architecture, geometry, and normalization without loading the dataset.
    original_path = sys.path[:]
    saved_mode = os.environ.get("B3_STATE_MODE")
    try:
        sys.path.insert(0, str(root / "code"))
        import train5 as training
    finally:
        sys.path[:] = original_path
        if saved_mode is None:
            os.environ.pop("B3_STATE_MODE", None)
        else:
            os.environ["B3_STATE_MODE"] = saved_mode
    metadata = json.loads(meta.read_bytes())
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    protocol = saved["protocol"]
    if ((protocol["task"], saved["group"], saved["epoch"], saved["steps"], protocol["observation_mode"])
            != ("I2", profile["group"], profile["epoch"], profile["updates"], profile["observation_mode"])
            or tuple(protocol["intents"]) != INTENTS or metadata["camera_order"] != ["overhead", "wrist"]
            or (metadata["history"], metadata["horizon"]) != (8, 8)
            or protocol["indices"]["metadata.json"] != profile["metadata_sha256"]):
        raise ValueError("I2 权重与训练协议不匹配")
    spec = SimpleNamespace(group=profile["group"], metadata=metadata, motion=protocol["observation_contract"])
    model = training.PhasePolicy(metadata).configure(spec)
    model.load_state_dict(saved["ema"], strict=True)
    # The OBS checkpoint contains only the two fine-tuned heads.
    # Apply them to the frozen J-P0 trunk before warming either inference path.
    if profile.get("post_head"):
        head = profile["post_head"]
        path = work / head["checkpoint"]
        if digest(path) != head["sha256"]:
            raise ValueError(f"I2 文件指纹不匹配 {path.name}")
        weights = torch.load(path, map_location="cpu", weights_only=True)
        modules = torch.nn.ModuleDict({"field": model.field, "gripper": model.gripper})
        modules.load_state_dict(weights["ema"], strict=True)
    model.to(device=device, memory_format=torch.channels_last).eval()
    return model, spec, training


def align_states(stamps, rows):
    """Fill missing older feedback only within the observed window, as in the field replay."""
    missing = [i for i, row in enumerate(rows) if row is None]
    if not missing:
        return np.asarray(rows, dtype=np.float32), missing
    # The scheduler already supplies the current observation. A leading gap takes
    # the first available point. Interior gaps use timestamp-linear interpolation.
    valid = [i for i, row in enumerate(rows) if row is not None]
    t = np.asarray(stamps, np.int64) - stamps[-1]
    data = np.asarray([rows[i] for i in valid], dtype=float)
    return np.stack([np.interp(t, t[valid], col) for col in data.T], axis=1).astype(np.float32), missing


class I2Predictor(I1Predictor):
    needs_window_feedback = True

    def __init__(self, profile, *, device="cuda"):
        self.post = None
        self.fit = None
        self.delta = None
        stages = profile.get("staged")
        if stages:
            both = {k: v for k, v in profile.items() if k != "staged"}
            self.post = I2Predictor(dict(both, **stages["post"]), device=device)
            profile = dict(both, **stages["front"])
            wrist = Path(WORK) / profile['wrist_file']
            if digest(wrist) != profile['wrist_sha256']:
                raise ValueError('I2 腕部对位文件指纹不匹配')
            with np.load(wrist, allow_pickle=False) as f:
                self.fit = dict(f)
        self.model, self.spec, self.training = load_model(profile, torch.device(device))
        self.relative_tool = True
        self.execution = 0
        self.close_windows = tuple(profile.get("prior_close_occupancy", ()))
        self.close_history = deque(maxlen=max(self.close_windows, default=0))
        self.history = deque(maxlen=HISTORY)
        self.reset_history()
        close, opened = profile["gripper_close_mm"], profile["gripper_open_mm"]
        self.targets = np.array([opened, close, close, opened], dtype=float)
        center = np.asarray(self.spec.metadata["state_center"], np.float32)
        self.rows = np.repeat(center[None], HISTORY, axis=0)
        self.graph = None
        warm = np.zeros((1, HISTORY, 2, 3, 144, 192), np.uint8)
        self._rollout(warm, center, center)
        if self.model.state_center.is_cuda:
            self._capture(warm)
            # Absorb the one-time CUDA graph upload before requesting a camera window.
            self._rollout(warm, center, center)

    def _discard_plan(self):
        # The scheduler discards a plan on session change, invalid feedback
        # or non-overlapping windows. A normal horizon refresh keeps history.
        super()._discard_plan()
        self.close_history.clear()
        self.handoff_pending = False
        self.delta = None
        self.in_post = False
        if self.post is not None:
            self.post.close_history.clear()

    def _forward(self, rgb, state):
        device = rgb.device
        idx = torch.arange(HISTORY, device=device)[None]
        with self.training.T.precision(device):
            arm, logits = self.model(rgb.flatten(0, 1), idx, state, torch.zeros((1, 6), device=device))
            return arm[0].float() * self.model.command_scale[:6], logits[0].float()

    @torch.inference_mode()
    def _capture(self, warm):
        # One fixed-shape forward only. Each replan replaces both inputs.
        device = self.model.state_center.device
        self.static_rgb = torch.as_tensor(warm, device=device)
        self.static_obs = torch.zeros((1, self.model.input_width), device=device)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._forward(self.static_rgb, self.static_obs)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.static_outputs = self._forward(self.static_rgb, self.static_obs)
        self.graph = graph

    @torch.inference_mode()
    def _rollout(self, images, feedback, anchor):
        # Only replan at the existing scheduler boundary. Keep the J35
        # chunk intact, even when the first closing intent is in its middle.
        if self.post is not None and self.handoff_pending:
            self.in_post = True
            self.post.rows = self.rows
            targets = self.post._rollout(images, feedback, anchor)
            self.intents = self.post.intents
            return targets
        tr, model = self.training, self.model
        meta = self.spec.metadata
        obs = tr.normalize(self.rows[None], model.mode, meta["state_center"], meta["state_scale"],
                           self.spec.motion["delta_scale"], tr.geom)
        if self.close_windows:
            # Training uses a fixed denominator even at the beginning of a run.
            past = list(self.close_history)
            self.block_prior = [2.0 * sum(past[-size:]) / size for size in self.close_windows]
            obs[0, :len(self.close_windows)] = self.block_prior
        device = model.state_center.device
        if self.graph is None:
            arm, logits = self._forward(torch.as_tensor(images, device=device), torch.as_tensor(obs, device=device))
        else:
            self.static_rgb.copy_(torch.from_numpy(images))
            self.static_obs.copy_(torch.from_numpy(obs))
            self.graph.replay()
            arm, logits = self.static_outputs
        poses = arm.cpu().numpy().astype(float)
        scores = logits.cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("I2 夹爪输出含非有限值")
        classes = scores.argmax(axis=1)
        self.intents = [INTENTS[i] for i in classes]
        # Match evaluate_i2.py by adding the local wrist offset before the single IK solve.
        if self.fit is not None:
            delta = shift(images[0, :, 1], self.fit)
            poses[:, :3] += delta
            self.delta = delta[-1].round(4).tolist()
        joints = solve(feedback[:6], poses)
        return np.column_stack([joints, self.targets[classes]])

    def predict_window(self, pixels, query, stamps, sequences):
        self.rows, missing = align_states(stamps, query["state_rows"])
        pred = super().predict_window(pixels, query, stamps, sequences)
        self.trace.update(state_rows=self.rows.tolist(), missing_state_indices=missing,
                          state_feedback_ns=query.get("state_feedback_ns"))
        if self.trace["ready"]:
            self.trace.update(jaw_intent=self.intents[self.trace["offset"]], jaw_plan=self.intents)
            if self.close_windows:
                # Consume only the selected step. Never feed the unused suffix
                # of a prediction, measured finger width, or future labels.
                self.trace.update(prior_close_features=self.block_prior,
                                  prior_steps=len(self.close_history))
                self.close_history.append(self.trace["jaw_intent"] in ("CLOSE", "HOLD"))
            if self.post is not None:
                closed = self.trace["jaw_intent"] in ("CLOSE", "HOLD")
                if not self.in_post:
                    self.trace['wrist_delta_mm'] = self.delta
                self.trace.update(policy_stage="post" if self.in_post else "J35",
                                  prior_steps=len(self.post.close_history),
                                  prior_close_features=self.post.block_prior if self.in_post else [0.0]*4)
                self.post.close_history.append(closed)
                self.handoff_pending = self.handoff_pending or closed
        return pred
