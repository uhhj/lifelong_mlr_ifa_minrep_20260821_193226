"""Score a locked policy on complete recorded trajectories. This module never opens a robot device."""

import argparse
import numpy as np
import torch

import train5 as tr
from train5 import ROOT, OLD, T, geom, read


RULE = ["approach_mm", "endpoint_mm", "rotation_deg", "epoch"]


@torch.inference_mode()
def predict(model, images, q, prepared):
    device = model.state_center.device
    im = torch.as_tensor(np.ascontiguousarray(images), device=device)
    obs = torch.as_tensor(prepared, device=device, dtype=torch.float32)
    assert obs.shape == (len(q), model.input_width)
    anchor = torch.zeros((len(q), 6), device=device)
    history = torch.arange(8 * len(im), device=device).reshape(-1, 8)
    with T.precision(device):
        arm, logits = model(im.flatten(0, 1), history, obs, anchor)
        relative = (arm.float() * model.command_scale[:6]).cpu().numpy().astype(float)
    xyz, rotation = geom.compose(np.asarray(q, dtype=float)[:, None, :6], relative)
    scores = logits.float().cpu().numpy()
    assert np.isfinite(scores).all() and np.isfinite(xyz).all() and np.isfinite(rotation).all()
    return xyz, rotation, scores.argmax(-1)


def round6(x):
    return round(float(x), 6)


def direction(ds):
    rows = [r for r in ds.markers if r["split"] == "train"]
    pt = lambda k: geom.fk(ds.state[[r[k] for r in rows], :6].astype(float))[0]
    v = (pt("release") - pt("close"))[:, :2]
    d = np.median(v / np.linalg.norm(v, axis=1, keepdims=True), axis=0)
    return d / np.linalg.norm(d), np.median(pt("close"),axis=0)
