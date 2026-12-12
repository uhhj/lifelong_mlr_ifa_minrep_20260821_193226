"""Train a relative six-axis ODE policy with a separate per-step gripper intent head."""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from stages import INTENTS, STAGES, SHARES, label_episodes, balanced_plans, quota

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "b3_drawer_state4_20261209"
BASE = ROOT.parent / "i1_ode_v3_bc_20261207"
GEOM = ROOT.parent / "i1_train50_ode_eef_abcd_20261208"
MODES = {"E": "clean", "F": "clean", "G": "noise", "H": "zero"}
os.environ["B3_STATE_MODE"] = "full"
sys.path.insert(0, str(OLD / "code"))
import b1train as original

original.initialize(BASE, GEOM)
T, geom, graph = original.T, original.E.G, original.graph


def read(path):
    return json.loads(path.read_bytes())


class Dataset(original.Dataset):
    def __init__(self, group):
        super().__init__(OLD / "cache")
        self.group = group
        self.jaw, self.stage, self.markers = label_episodes(
            self, read(OLD / "audit/episode_audit.json"), geom
        )
        train_ids = np.sort(self.starts["train"])
        self.stage_pools = [train_ids[self.stage[train_ids] == n] for n in range(5)]
        assert all(len(p) for p in self.stage_pools)
        # The initial, unrelated jaw adjustment in rank 65 is ambiguous for OPEN.
        self.valid = self.valid.copy()
        for row in self.markers:
            if row["rank"] == 65:
                self.valid[row["start"] : row["close"] - 113 + 33] = False

    def plans(self, epoch, group):
        self.phase_counts = np.zeros(5, np.int64)
        if self.group == "E":
            source = super().plans(epoch, group)
        else:
            self.batch_counts = []
            self.sampled_episodes.fill(0)
            source = balanced_plans(self, epoch)
        for blocks, ordinary, flags in source:
            if self.group != "E":
                self._record(blocks)
            self.phase_counts += np.bincount(self.stage[blocks.ravel()], minlength=5)
            yield blocks, ordinary, flags
        if self.group != "E":
            np.testing.assert_array_equal(self.phase_counts, quota(epoch))


class PhasePolicy(T.I1Policy):
    def __init__(self, metadata, weights=None):
        super().__init__(metadata, weights)
        self.gripper[-1] = nn.Linear(self.gripper[-1].in_features, 8 * len(INTENTS))

    def forward(self, images, history, obs, start, jitter=None):
        condition = self.encode(images, history, jitter)
        arm = self.integrate(start, obs, condition)
        logits = self.gripper(torch.cat((condition, obs), dim=-1)).float()
        return arm, logits.reshape(len(obs), 8, len(INTENTS))


def build(ds, pretrained):
    torch.manual_seed(T.SEED)
    weights = Path(torch.hub.get_dir()) / "checkpoints/resnet18-f37072fd.pth" if pretrained else None
    return PhasePolicy(ds.metadata, weights).to(device="cuda", memory_format=torch.channels_last)


def protocol(ds):
    old = original.protocol(ds)
    old.update(
        group=ds.group,
        observation_mode=MODES[ds.group],
        observation_contract={
            "clean": "full state",
            "noise": "six joints sigma 0.22 deg clipped to 0.60 deg",
            "zero": "drop normalized six joints together with p=0.10",
        }[MODES[ds.group]],
        sampling="C10 original" if ds.group == "E" else dict(stages=STAGES, percent=SHARES.tolist()),
        trainer=T.file_hash(Path(__file__)),
        stage_code=T.file_hash(ROOT / "code/stages.py"),
        stages_sha=hashlib.sha256(ds.stage.tobytes()).hexdigest(),
        intent_sha=hashlib.sha256(ds.jaw.astype("<i8").tobytes()).hexdigest(),
        mask_sha=hashlib.sha256(ds.valid.tobytes()).hexdigest(),
        intents=list(INTENTS),
        loss="normalized arm MSE + masked four-class cross entropy",
        selection="validation approach_mm, endpoint_mm, rotation_deg, epoch; EMA every five epochs",
        original_trainer=T.file_hash(OLD / "code/b1train.py"),
    )
    return json.loads(json.dumps(old))


def preflight(ds, run):
    run.mkdir(exist_ok=True, parents=True)
    original.audit(ds, run)
    pre = read(run / "preflight.json")
    frozen = read(OLD / "variants/full/preflight.json")
    assert pre["relative_label_sha256"] == frozen["relative_label_sha256"]
    assert pre["protocol"]["indices"] == frozen["protocol"]["indices"]
    assert pre["protocol"]["frozen"] == frozen["protocol"]["frozen"]
    if ds.group == "E":
        assert pre["epoch_plan"] == frozen["epoch_plan"]
    pre["protocol"] = protocol(ds)
    train = ds.owner
    pre["label_stats"] = {}
    for name in ("train", "val", "test"):
        ids = np.flatnonzero(
            np.isin(train, [i for i, e in enumerate(ds.metadata["episodes"]) if e["split"] == name])
        )
        pre["label_stats"][name] = dict(
            valid=int(ds.valid[ids].sum()),
            masked=int((~ds.valid[ids]).sum()),
            classes=np.bincount(ds.jaw[ids[ds.valid[ids]]], minlength=4).tolist(),
            stages=np.bincount(ds.stage[ds.starts[name]], minlength=5).tolist(),
        )
    T.json_write(run / "preflight.json", pre)
    T.json_write(run / "phase_marks.json", ds.markers)


def epoch_pass(ds, model, ema, opt, epoch, dest, expected, smoke=False):
    device = torch.device("cuda")
    model.train()
    jaw_labels = torch.as_tensor(ds.jaw, device=device)
    aug = torch.Generator(device=device).manual_seed(96000 + T.SEED + epoch)
    jitter = np.random.default_rng(3000 + T.SEED + epoch)
    sums = torch.zeros(2, device=device)
    denom = np.zeros(2, np.int64)
    fingerprint = hashlib.sha256()
    t0 = time.monotonic()
    trace = []
    for b, (blocks, ordinary, _) in enumerate(ds.plans(epoch, "B"), 1):
        fingerprint.update(blocks.astype("<i8").tobytes())
        fingerprint.update(ordinary.tobytes())
        n = blocks.size
        valid = int(ds.valid[blocks.reshape(-1, 1) + np.arange(8)].sum())
        denom += [n * 48, valid]
        jt = T.jitter_parameters(jitter)
        for param in opt.param_groups:
            param["lr"] = T.lr_at((epoch - 1) * 321 + b - 1, 321)
        opt.zero_grad(set_to_none=True)
        for ids in blocks:
            rgb, rev, q, prior, _, mask = ds.pack(ids, device)
            obs = T.normalize_observation(model, q, MODES[ds.group], aug)
            rel = torch.as_tensor(ds.relative[ids], device=device)
            target = rel / model.command_scale[:6]
            future = ids[:, None] + np.arange(8)
            labels = jaw_labels[torch.as_tensor(future, device=device)]
            if smoke:
                assert torch.isfinite(target).all() and torch.equal(
                    obs[:, 6], model.state_normalized(q)[:, 6]
                )
                np.testing.assert_array_equal(mask.cpu().numpy(), ds.valid[future])
                np.testing.assert_array_equal(labels.cpu().numpy(), ds.jaw[future])
                for j, i in enumerate(ids):
                    if i in ds.first:
                        np.testing.assert_array_equal(
                            rgb[rev[j, :7]].cpu().numpy(), ds.extra[ds.first[i]]
                        )
            start = torch.zeros_like(q[:, :6]).contiguous()
            with T.precision(device):
                arm, logits = model(rgb, rev, obs, start, jt)
            if smoke:
                trace.append(torch.cat((arm, logits), -1).detach().cpu())
            xyz_loss = F.mse_loss(arm, target, reduction="sum")
            per = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), reduction="none")
            jaw_loss = (per * mask.flatten()).sum()
            (xyz_loss / (n * 48) + jaw_loss / max(1, valid)).backward()
            sums += torch.stack([xyz_loss.detach(), jaw_loss.detach()])
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if smoke:
            grads = [float(next(x.parameters()).grad.norm()) for x in model.encoders]
            assert (
                min(grads) > 0
                and model.gripper[-1].weight.grad.norm() > 0
                and model.field.output.weight.grad.norm() > 0
            )
            assert torch.isfinite(torch.cat(trace)).all()
        opt.step()
        T.ema_step(ema, model)
        if smoke:
            return torch.cat(trace), dict(
                n=n,
                valid=valid,
                grad=float(norm),
                vision=grads,
                losses=(sums.cpu().numpy() / denom).tolist(),
            )
        if b in (1, 10, 40, 80, 120, 160, 200, 240, 280, 320):
            T.json_write(
                dest / "status.json",
                dict(
                    stage="training",
                    group=ds.group,
                    at=T.stamp(),
                    epoch=epoch,
                    batch=b,
                    steps=(epoch - 1) * 321 + b,
                    seconds=time.monotonic() - t0,
                    losses=(sums.cpu().numpy() / denom).tolist(),
                ),
            )
    assert b == 321 and fingerprint.hexdigest() == expected["rows"] and denom[0] == 10243 * 48
    counts = np.sum(ds.batch_counts, axis=0)
    assert counts.tolist() == expected["count"]
    return dict(
        epoch=epoch,
        steps=epoch * 321,
        seconds=time.monotonic() - t0,
        losses=(sums.cpu().numpy() / denom).tolist(),
        rows=fingerprint.hexdigest(),
        phase_counts=ds.phase_counts.tolist(),
        batch_counts=counts.tolist(),
        episode_counts=ds.sampled_episodes.tolist(),
    )


def fresh(ds):
    model = build(ds, True)
    return (
        model,
        copy.deepcopy(model).eval().requires_grad_(False),
        T.make_optimizer(model, torch.device("cuda")),
    )


def load_ema(ds, path, pre):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["protocol"] == pre["protocol"] and ck["group"] == ds.group
    model = build(ds, False)
    model.load_state_dict(ck["ema"])
    return model.eval()


def smoke(ds, run, pre):
    path = run / "smoke"
    path.mkdir(exist_ok=True)
    model, ema, opt = fresh(ds)
    device = torch.device("cuda")
    probe = dict(mode=MODES[ds.group])
    if MODES[ds.group] != "clean":
        sample = torch.as_tensor(ds.state[ds.starts["train"][:512]], device=device)
        obs = T.normalize_observation(
            model, sample, MODES[ds.group], torch.Generator(device=device).manual_seed(5811)
        )
        normal = model.state_normalized(sample)
        assert torch.equal(obs[:, 6], normal[:, 6])
        if ds.group == "G":
            change = torch.rad2deg((obs[:, :6] - normal[:, :6]) * model.state_scale[:6])
            probe = dict(peak_deg=float(change.abs().max()), sd_deg=float(change.std()))
            assert 0.4 <= probe["peak_deg"] <= 0.601
        else:
            dropped = (obs[:, :6] == 0).all(1)
            probe = dict(dropped=int(dropped.sum()), n=len(sample))
            assert 0 < probe["dropped"] < len(sample) and torch.equal(obs[~dropped], normal[~dropped])
    trace, stats = epoch_pass(ds, model, ema, opt, 1, path, None, True)
    del model, ema, opt
    model, ema, opt = fresh(ds)
    graph.install(T)(model, ds, ds.starts["train"][:8], device)
    captured, _ = epoch_pass(ds, model, ema, opt, 1, path, None, True)
    torch.testing.assert_close(trace, captured, rtol=2e-4, atol=2e-5)
    weight = path / "smoke_ema.pt"
    T.checkpoint_write(
        weight, dict(group=ds.group, protocol=pre["protocol"], epoch=0, ema=ema.state_dict())
    )
    loaded = load_ema(ds, weight, pre)
    assert all(torch.equal(t, loaded.state_dict()[k]) for k, t in ema.state_dict().items())
    with torch.no_grad(), T.precision(device):
        rgb, h, q, *_ = ds.pack(ds.starts["val"][:8], device)
        xyz, jaw = loaded(rgb, h, loaded.state_normalized(q), torch.zeros_like(q[:, :6]).contiguous())
        assert xyz.shape == (8, 8, 6) and jaw.shape == (8, 8, 4)
        assert torch.isfinite(xyz).all() and torch.isfinite(jaw).all()
    T.json_write(
        path / "pass.json",
        dict(
            protocol=pre["protocol"],
            passed=True,
            batch=stats,
            augment=probe,
            validation_batch=8,
            graph_diff=float((captured - trace).abs().max()),
            ema_reload=True,
            peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 2**20, 2),
        ),
    )


def train(ds, run, pre):
    dest = run / "weights"
    dest.mkdir(exist_ok=True)
    assert read(run / "smoke/pass.json")["protocol"] == pre["protocol"]
    model, ema, opt = fresh(ds)
    last = dest / "latest.pt"
    history = []
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        assert ck["protocol"] == pre["protocol"] and ck["steps"] == 321 * ck["epoch"] == 321 * len(
            ck["history"]
        )
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optim"])
        history = ck["history"]
        del ck
    graph.install(T)(model, ds, ds.starts["train"][:8], torch.device("cuda"))
    for epoch in range(len(history) + 1, 51):
        record = epoch_pass(ds, model, ema, opt, epoch, dest, pre["epoch_plan"][epoch - 1])
        history.append(record)
        ck = dict(
            ema=ema.state_dict(), epoch=epoch, steps=epoch * 321, group=ds.group, protocol=pre["protocol"]
        )
        if epoch % 5 == 0:
            T.checkpoint_write(dest / f"ema_{epoch:03d}.pt", ck)
        T.checkpoint_write(
            last, dict(**ck, model=model.state_dict(), optim=opt.state_dict(), history=history)
        )
        T.json_write(dest / "history.json", history)
        T.json_write(
            dest / "status.json", dict(stage="epoch_complete", at=T.stamp(), group=ds.group, **record)
        )
    assert len(history) == 50 and history[-1]["steps"] == 16050
    hashes = {p.name: T.file_hash(p) for p in sorted(dest.glob("ema_*.pt"))}
    assert len(hashes) == 10
    T.json_write(dest / "history.json", history)
    T.json_write(
        dest / "status.json", dict(stage="complete", steps=16050, epoch=50, at=T.stamp(), sha=hashes)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=MODES)
    parser.add_argument("action", choices=("preflight", "smoke", "train"))
    args = parser.parse_args()
    ds = Dataset(args.group)
    run = ROOT / "variants" / ds.group
    if args.action == "preflight":
        preflight(ds, run)
    else:
        pre = read(run / "preflight.json")
        assert pre["verified"] and pre["protocol"] == protocol(ds)
        (smoke if args.action == "smoke" else train)(ds, run, pre)
