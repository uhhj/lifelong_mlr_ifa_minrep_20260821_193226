"""Pure I1 prediction adapter for the existing PiPER console."""

import argparse
from collections import deque
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re

import cv2
import numpy as np
import torch

from catalog import WORK


GROUPS = ("C", "B")
CAMERAS = ("overhead", "wrist")
HISTORY = HORIZON = 8
HEIGHT, WIDTH = 144, 192
EPOCH, UPDATES = 15, 4815
GAP_NS = 50_000_000
V3_MANIFEST = "4d303ca0b36f88f41b6c8ea2593ea8776f17b0bb33a624beb2b26578ede45561"
MANIFEST = "f317e2461ca3edab1d7d0fc5d408a8ea7a4ea53e02c4da390dad62a1892aa83a"
SAMPLING_MANIFEST = "351b9c2e8d934c98cfbf42e8bd35cd789279e42a59b2eeabaa00d4a97563b5f5"
PIXELS = (2, HEIGHT, WIDTH, 3)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def checked_bytes(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"I1 文件指纹不匹配：{path.name}")
    return raw


def seven(raw):
    value = np.asarray(raw, dtype=np.float32)
    require(value.shape == (7,) and np.isfinite(value).all(), "I1 六轴或夹爪输入无效")
    return value


def load_pinned(profile, device):
    task, family, group = (profile[key] for key in ("task", "family", "group"))
    require(task == "I1" and family == "ODE" and group in GROUPS + ("D", "A"), "I1 任务、模型类型或试验组不匹配")
    train50 = group in ("D","A")
    if train50:
        import i1_train50
        epoch = i1_train50.SPECS[group][0]
        require(profile["sampling_manifest_sha256"] == SAMPLING_MANIFEST, "I1 采样清单不匹配")
    else:
        epoch = EPOCH
        require(profile.get("epoch", EPOCH) == EPOCH and profile["updates"] == UPDATES, "I1 训练轮次或更新数不匹配")
        require((profile["manifest_sha256"], profile["sampling_manifest_sha256"]) == (V3_MANIFEST, SAMPLING_MANIFEST),
                "I1 数据清单指纹不匹配")
    for key in ("sha256", "model_sha256", "metadata_sha256"):
        require(isinstance(profile[key], str) and re.fullmatch(r"[0-9a-f]{64}", profile[key]), f"I1 缺少有效指纹：{key}")
    run = Path(WORK).parent / "offline_diagnostics/i1_ode_v3_bc_20261207"
    model_path = run / "code/model.py"
    metadata = json.loads(checked_bytes(run / "cache/metadata.json", profile["metadata_sha256"]))
    require((metadata["dataset_manifest_sha256"], metadata["sampling_manifest_sha256"]) == (MANIFEST, SAMPLING_MANIFEST)
            and (metadata["history"], metadata["horizon"]) == (HISTORY, HORIZON)
            and metadata["camera_order"] == list(CAMERAS)
            and metadata["image_shape"] == [15822, 2, 3, HEIGHT, WIDTH], "I1 缓存模型输入不匹配")
    model_source = checked_bytes(model_path, profile["model_sha256"])
    spec = importlib.util.spec_from_file_location("_piper_i1_model_" + profile["model_sha256"][:16], model_path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(model_source, str(model_path), "exec"), module.__dict__)
    base = run.parent / i1_train50.BASE if train50 else run
    path = base / group / f"ema_{epoch:03d}.pt"
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
        require(h.hexdigest() == profile["sha256"], "I1 EMA 权重指纹不匹配")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    if train50:
        return i1_train50.load(profile,device,WORK,require,checked_bytes,module,metadata,checkpoint)
    plan = checkpoint["protocol"]
    # v3 records the epoch of the EMA separately from the scheduled training budget.
    require(checkpoint["epoch"] == EPOCH and checkpoint["steps"] == UPDATES
            and plan["group"] == group and plan["cache"]["metadata.json"] == profile["metadata_sha256"]
            and plan["assets"]["model.py"] == profile["model_sha256"], "I1 EMA15 训练协议不匹配")
    model = module.I1Policy(metadata)
    for name in ("state_center", "state_scale", "command_center", "command_scale"):
        require(torch.equal(getattr(model, name), checkpoint["ema"][name]), f"I1 归一化统计不匹配：{name}")
    model.load_state_dict(checkpoint["ema"], strict=True)
    return model.to(device=device, memory_format=torch.channels_last).eval(), module.predict_raw, metadata


class I1Predictor:
    acknowledged_axes = 6

    def __init__(self, profile, *, device="cuda"):
        self.model, self.predict_raw, metadata = load_pinned(profile, torch.device(device))
        self.history = deque(maxlen=HISTORY)
        self.execution = 0
        self.reset_history()
        # Warm the actual inference shape before the runner opens the cameras.
        warmup = np.zeros((1, HISTORY, 2, 3, HEIGHT, WIDTH), dtype=np.uint8)
        self.relative_tool = profile["group"] == "D"
        if self.relative_tool:
            from i1_train50 import local_actions
            from i1_eef_ik import solve
            local_actions(self.model,warmup)
            solve(np.asarray(metadata["state_center"][:6]),np.zeros((8,6)))
        else:
            self._rollout(warmup, seven(metadata["state_center"]), seven(metadata["command_center"]))

    @staticmethod
    def prepare_views(images):
        """Return HWC RGB views for the existing lossless model-input archive."""
        require(len(images) == 2, "I1 需要俯视和腕部两路图像")
        views = []
        for frame in images:
            require(frame.shape == (480, 640, 3) and frame.dtype == np.uint8, "I1 需要 640×480 BGR 原图")
            small = cv2.resize(frame, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            views.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        return np.stack(views)

    def _discard_plan(self):
        self.chunk = None
        self.next_step = 0
        self.plan_stamp = None
        self.anchor = None

    def reset_history(self):
        self.history.clear()
        self._discard_plan()
        self.last_stamp = 0
        self.last_sequences = None
        self.last_result = None
        self.last_dispatch_stamp = None
        self.trace = {"ready": False}

    def _rollout(self, images, feedback, anchor):
        result = self.predict_raw(self.model, images, feedback[None], anchor[None])
        require(result.shape == (1, HORIZON, 7) and np.isfinite(result).all(), "I1 八步预测不完整或含非有限值")
        return result[0]

    def predict_window(self, pixels, query, stamps, sequences):
        """Use the actual consecutive camera history, including unsent observations."""
        n = len(stamps)
        if not 0 < n <= HISTORY or len(sequences) != n or pixels.shape != (n, *PIXELS):
            raise ValueError("I1 相机历史与图像不匹配")
        sequences = list(map(tuple, sequences))
        for i in range(1, n):
            if not (0 < stamps[i] - stamps[i-1] <= GAP_NS and
                    sequences[i] == tuple(x + 1 for x in sequences[i-1])):
                self.reset_history()
                raise ValueError("I1 八帧历史中断")
        return self.predict_recorded(pixels[-1], dict(query, camera_sequences=sequences[-1]),
                                     stamps[-1], window=(pixels, stamps, sequences))

    def predict_recorded(self, pixels, query, stamp, *, window=None):
        """Select one learned goal per admitted camera pair. The console owns actuation."""
        require(pixels.shape == PIXELS and pixels.dtype == np.uint8, "I1 模型图像须为两路 192×144 RGB")
        active = query["mode_at_query"] == "execute"
        execution = query["execution"]
        require(query["mode_at_query"] in ("preview", "execute") and type(execution) is int
                and execution >= 0 and active == bool(execution), "I1 会话模式无效")
        require(type(stamp) is int and stamp > 0, "I1 相机时间戳无效")
        force_reset = query.get("reset_history", False)
        require(type(force_reset) is bool, "I1 历史重置状态无效")
        seq = query.get("camera_sequences")
        if seq is not None:
            require(isinstance(seq, (tuple, list)) and len(seq) == 2 and all(type(x) is int and x >= 0 for x in seq),
                    "I1 双相机帧序号无效")
            seq = tuple(seq)
        if not self.history or force_reset:
            self.reset_history()
        if self.last_stamp and stamp <= self.last_stamp:
            self.reset_history()
            raise ValueError("I1 相机时间戳未递增")
        if seq is not None and self.last_sequences is not None:
            jumps = [new - old for new, old in zip(seq, self.last_sequences)]
            if min(jumps) < 1:
                self.reset_history()
                raise ValueError("I1 双相机帧序号未递增")
        else:
            jumps = ()
        advance = 1
        reason = "warmup" if self.chunk is None else None
        if window is None:
            if (self.last_stamp and stamp - self.last_stamp > GAP_NS) or any(jump > 1 for jump in jumps):
                self.reset_history()
        elif self.last_stamp:
            # Only carry an old plan forward across a proven overlap. Each
            # elapsed camera pair consumes one step, even if never dispatched.
            _, stamps, sequences = window
            if self.last_stamp in stamps and sequences[stamps.index(self.last_stamp)] == self.last_sequences:
                advance = len(stamps) - 1 - stamps.index(self.last_stamp)
            else:
                self._discard_plan()
                reason = "window_changed"
        if execution != self.execution:
            # Continuous preview frames can warm the first execution block.
            # Its action anchor and acknowledgement belong to the new execution.
            self._discard_plan()
            reason = "session_changed"
            self.last_result = None
            self.last_dispatch_stamp = None
            self.execution = execution
        feedback = seven(query["q"])
        anchor = seven(query["previous_sent"]) if active else feedback
        if active and self.last_result is not None:
            if query["previous_stamp"] != self.last_dispatch_stamp:
                self.reset_history()
                raise ValueError("I1 上一目标缺少执行台确认")
        # Reuse absolute targets, never integrate a clipping residual or
        # restart RK4 just because the rate limiter adjusted a previous step.
        # D35 decodes a whole block at image-time feedback. Joint models use the acknowledged anchor.
        self.last_stamp, self.last_sequences = stamp, seq
        if window is not None:
            self.history.clear()
            self.history.extend(window[0])
        else:
            self.history.append(pixels.copy())
        if len(self.history) < HISTORY:
            self._discard_plan()
            self.trace = {"ready": False, "execution": execution, "history_length": len(self.history)}
            return feedback.tolist()
        if self.chunk is not None:
            self.next_step += advance - 1
        if self.chunk is None or self.next_step >= HORIZON:
            reason = reason or "horizon"
            frames = np.stack(self.history).transpose(0, 1, 4, 2, 3)[None]
            self.chunk = self._rollout(np.ascontiguousarray(frames), feedback, anchor)
            self.next_step = 0
            self.plan_stamp = stamp
            self.anchor = (feedback if self.relative_tool else anchor).tolist()
        offset = self.next_step
        result = self.chunk[offset]
        self.next_step += 1
        self.trace = {"ready": True, "execution": execution, "chunk_stamp": self.plan_stamp, "offset": offset,
                      "advance": advance, "recomputed": offset == 0, "solve_reason": reason,
                      "anchor": self.anchor, "previous_sent": anchor.tolist() if active else None}
        self.last_result = result.copy() if active else None
        self.last_dispatch_stamp = stamp if active else None
        return result.tolist()


def main():
    parser = argparse.ArgumentParser(description="Read-only load and warmup of one pinned I1 policy")
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    opts = parser.parse_args()
    profile = json.loads(opts.profile.read_bytes())
    I1Predictor(profile, device=opts.device)
    print(json.dumps({"warmup": "pass", "group": profile["group"], "epoch": profile.get("epoch", EPOCH), "device": opts.device}), flush=True)


if __name__ == "__main__":
    main()
