"""Causal eight-frame proprioception and a wrist-only spatial branch."""

import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

MODES = {
    "I": "current_all",
    "J": "current_width",
    "K": "joint_history",
    "L": "tool_history",
    "M": "tool_history",
}


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f4").tobytes()).hexdigest()


def histories(ds):
    startup = json.loads((ds.root / "startup.json").read_bytes())
    stamp = np.load(ds.root / "stamps_ns.npy", mmap_mode="r")
    data = np.full((len(ds.state), 8, 7), np.nan, dtype=np.float32)
    for ids in ds.starts.values():
        idx = ids[:, None] + np.arange(-7, 1)
        assert not ds.gap[idx[:, :7]].any() and (ds.owner[idx] == ds.owner[ids, None]).all()
        data[ids] = ds.state[idx]
    prefix = []
    for ep, st in zip(ds.metadata["episodes"], startup):
        if st["status"] != "eligible":
            continue
        path = (
            ds.root.parents[2] / "agilex_data_tools" / "recordings" / ep["episode_id"] / "alignment.jsonl"
        )
        rows = [json.loads(s) for s in path.read_bytes().splitlines() if s.strip()]
        start, end = st["obs_rows_inclusive"]
        assert end - start == 7 and end == ep["source_rows_inclusive"][0]
        raw = rows[start : end + 1]
        ns = np.array([r["sample_monotonic_ns"] for r in raw])
        assert np.all((np.diff(ns) > 0) & (np.diff(ns) <= 50_000_000))
        state = np.array(
            [r["feedback"]["joints_rad"] + [r["feedback"]["gripper_mm"]] for r in raw], dtype=np.float32
        )
        i = ep["start"]
        assert stamp[i] == ns[-1] and np.isfinite(state).all()
        np.testing.assert_allclose(state[-1], ds.state[i], rtol=0, atol=1e-5)
        state[-1] = ds.state[i]
        data[i] = state
        prefix.append(i)
    assert all(i in prefix for i in ds.first)
    return data, prefix


def motion_arrays(q, mode, geom):
    if mode == "joint_history":
        return np.diff(q[:, :, :6], axis=1)
    if mode == "tool_history":
        delta = geom.relative(q[:, :-1, :6].astype(float), q[:, 1:, :6].astype(float))
        return np.concatenate([delta, np.diff(q[:, :, 6:7], axis=1)], axis=2)
    return None


def normalize(q, mode, center, scale, delta_scale, geom):
    q = np.asarray(q, dtype=np.float32)
    assert q.shape[1:] == (8, 7) and np.isfinite(q).all()
    obs = (q[:, -1] - np.asarray(center, np.float32)) / np.asarray(scale, np.float32)
    if mode == "current_width":
        obs[:, :6] = 0.0
    if delta_scale is not None:
        d = motion_arrays(q, mode, geom) / np.asarray(delta_scale)
        obs = np.concatenate([d.reshape(len(q), -1), obs[:, 6:7]], axis=1)
    assert np.isfinite(obs).all()
    return np.ascontiguousarray(obs, dtype=np.float32)


def prepare(ds, geom):
    h, prefix = histories(ds)
    ids = np.sort(np.r_[ds.starts["train"], list(ds.first)]).astype(int)
    mode = MODES[ds.group]
    delta = motion_arrays(h[ids], mode, geom)
    scale = None
    if delta is not None:
        floor = [1e-4] * 6 if mode == "joint_history" else [0.05] * 3 + [1e-4] * 3 + [0.1]
        scale = np.maximum(np.percentile(np.abs(delta), 99, axis=(0, 1)), floor).tolist()
    valid = np.sort(np.concatenate([*ds.starts.values(), np.array(prefix)])).astype(int)
    assert len(np.unique(valid)) == len(valid) and np.isfinite(h[valid]).all()
    x = normalize(h[valid], mode, ds.metadata["state_center"], ds.metadata["state_scale"], scale, geom)
    ds.inputs = np.full((len(h), x.shape[1]), np.nan, dtype=np.float32)
    ds.inputs[valid] = x
    assert np.array_equal(h[valid, -1], ds.state[valid])
    ds.motion = dict(
        features=mode,
        width=x.shape[1],
        delta_scale=scale,
        scale_fit=len(ids),
        prefix=len(prefix),
        history_sha=sha(h[valid]),
        normalized_sha=sha(x),
        normalization="original training state scale, incremental features use zero and training-only per-channel p99 absolute across all 7 steps",
    )
    ds.history_q = h


class SpatialWrist(nn.Module):
    """Keep the original wrist encoder and add soft coordinates from ResNet layer2."""

    def __init__(self, encoder):
        super().__init__()
        self.trunk = encoder.backbone
        self.project = encoder.project
        self.heatmap = nn.Conv2d(128, 32, 1)
        self.fusion = nn.Sequential(nn.Linear(64, 128), nn.LayerNorm(128))
        y, x = torch.meshgrid(torch.linspace(-1, 1, 18), torch.linspace(-1, 1, 24), indexing="ij")
        self.register_buffer("grid", torch.stack((x.flatten(), y.flatten()), dim=1))

    def forward(self, x):
        for k, layer in enumerate(self.trunk):
            x = layer(x)
            if k == 5:
                weights = self.heatmap(x).flatten(2).float().softmax(2)
                xy = (weights @ self.grid).flatten(1)
        return self.project(x) + self.fusion(xy)
