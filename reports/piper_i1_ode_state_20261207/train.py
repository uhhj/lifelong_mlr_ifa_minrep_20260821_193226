"""Train the three matched I1 ODE state-observation conditions."""

import argparse
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from functools import partial
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from model import ARM_DIMS, HISTORY, HORIZON, I1Policy, INTEGRATION_GAIN, predict_raw


GROUPS = ("clean", "noise", "zero")
ZONE = timezone(timedelta(hours=8))
EPOCHS = 50
SCHEDULE_EPOCHS = 100
BATCH = 32
LR = 1e-4
WARMUP = 500
SEED = 42
EMA_DECAY = 0.995
CONTRACTION = 0.7
MILESTONES = {1, 5, 10, 20, 35, 50}


def stamp():
    return datetime.now(ZONE).isoformat(timespec="seconds")


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(partial(stream.read, 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_write(path, value):
    stage = path.with_suffix(path.suffix + ".tmp")
    stage.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    os.replace(stage, path)


def checkpoint_write(path, value):
    stage = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, stage)
    os.replace(stage, path)


def load_model(checkpoint, metadata, device="cuda"):
    """Read a trained EMA policy for deterministic batched raw-unit evaluation."""
    if not isinstance(metadata, dict):
        metadata = json.loads(Path(metadata).read_bytes())
    record = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    model = I1Policy(metadata)
    for name in ("state_center", "state_scale", "command_center", "command_scale"):
        if not torch.equal(model.state_dict()[name], record["ema"][name]):
            raise ValueError(f"Checkpoint/cache normalization mismatch for {name}")
    model.load_state_dict(record["ema"], strict=True)
    return model.to(device=device, memory_format=torch.channels_last).eval()


class Cache:
    def __init__(self, directory):
        d = Path(directory)
        self.metadata = json.loads((d / "metadata.json").read_bytes())
        self.signature = {f.name: file_hash(f) for f in (d / "metadata.json", d / "train.npy", d / "val.npy", d / "test.npy")}
        self.images = np.load(d / "images.npy", mmap_mode="r", allow_pickle=False)
        self.state = np.load(d / "state.npy", allow_pickle=False)
        self.command = np.load(d / "command.npy", allow_pickle=False)
        self.valid = np.load(d / "gripper_valid.npy", allow_pickle=False)
        self.starts = {k: np.load(d / f"{k}.npy", allow_pickle=False) for k in ("train", "val", "test")}
        n = len(self.state)
        if self.images.shape != (n, 2, 3, 144, 192) or self.images.dtype != np.uint8:
            raise ValueError("Unexpected I1 RGB cache")
        if self.state.shape != (n, 7) or self.command.shape != self.state.shape or self.valid.shape != (n,):
            raise ValueError("Unexpected I1 state or command cache")
        if not np.isfinite(self.state).all() or not np.isfinite(self.command).all():
            raise ValueError("Non-finite I1 state or command")
        union = np.concatenate(tuple(self.starts.values()))
        if (len(np.unique(union)) != len(union) or union.min() < HISTORY - 1
                or union.max() + HORIZON > n or any(v.ndim != 1 or len(v) < BATCH for v in self.starts.values())):
            raise ValueError("Invalid or overlapping cached window starts")

    def batch(self, starts, device):
        history_rows = starts[:, None] + np.arange(1 - HISTORY, 1)
        unique, inverse = np.unique(history_rows, return_inverse=True)
        future = starts[:, None] + np.arange(HORIZON)
        tensor = partial(torch.as_tensor, device=device)
        return (tensor(self.images[unique]), tensor(inverse.reshape(history_rows.shape)),
                tensor(self.state[starts]), tensor(self.command[starts - 1]), tensor(self.command[future]),
                tensor(self.valid[future], dtype=torch.bool))

    def motion_scales(self):
        step = np.abs(self.command[self.starts["train"], :ARM_DIMS] - self.command[self.starts["train"] - 1, :ARM_DIMS])
        return np.array([min(float(np.median(c[c > 1e-6])), math.radians(0.286)) if np.any(c > 1e-6) else 0.0
                         for c in step.T], dtype=np.float32)


def jitter_parameters(rng):
    return tuple((int(rng.integers(-4, 5)), int(rng.integers(-4, 5)), float(rng.uniform(0.92, 1.08)),
                  float(rng.uniform(-0.04, 0.04))) for _ in range(2))


def epoch_order(starts, epoch):
    """Shuffle contiguous blocks identically per group and encode overlapping histories once."""
    ids = np.sort(starts)
    blocks = [ids[i:i+4] for i in range(0, len(ids), 4)]
    permutation = np.random.default_rng(SEED + epoch).permutation(len(blocks))
    return np.concatenate([blocks[i] for i in permutation])


def normalize_observation(model, raw, group, rng):
    ref = model.state_normalized(raw)
    if group == "clean":
        return ref
    obs = ref.clone()
    n = len(obs)
    if group == "noise":
        noise = torch.randn((n, ARM_DIMS), generator=rng, device=obs.device) * math.radians(0.22)
        obs[:, :ARM_DIMS] += noise.clamp(-math.radians(0.60), math.radians(0.60)) / model.state_scale[:ARM_DIMS]
        return obs
    if group == "zero":
        dropped = torch.rand((n, 1), generator=rng, device=obs.device) < 0.10
        obs[:, :ARM_DIMS] = torch.where(dropped, 0.0, ref[:, :ARM_DIMS])
        return obs
    raise ValueError(group)


def normalize_supervision(model, prior, future, start_perturb=None):
    anchor = model.command_normalized(prior)[:, :ARM_DIMS]
    labels = model.command_normalized(future)
    if start_perturb is not None:
        delta = start_perturb / model.command_scale[:ARM_DIMS]
        decay = CONTRACTION ** torch.arange(1, HORIZON+1, dtype=labels.dtype, device=labels.device)
        labels = labels.clone()
        labels[:, :, :ARM_DIMS] += delta[:, None, :] * decay[None, :, None]
        anchor = anchor + delta
    return anchor, labels


def loss_sums(predictions, labels, valid):
    arm = F.mse_loss(predictions[:, :, :ARM_DIMS], labels[:, :, :ARM_DIMS], reduction="sum")
    per_slot = F.smooth_l1_loss(predictions[:, :, ARM_DIMS], labels[:, :, ARM_DIMS], beta=0.1, reduction="none")
    return arm, (per_slot * valid).sum()


def precision(device):
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type=device.type, enabled=False)


@torch.no_grad()
def ema_step(ema, model):
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1-EMA_DECAY)


def lr_at(step, batches):
    if step < WARMUP:
        return LR * (step+1) / WARMUP
    u = (step-WARMUP) / max(1, batches*SCHEDULE_EPOCHS-WARMUP)
    return LR * (1 + math.cos(math.pi * min(u, 1.0))) / 2


def make_optimizer(model, device):
    return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4, fused=(device.type == "cuda"))


def run_epoch(model, cache, split, epoch, batch_size, microbatch, device, *, group="clean", optimizer=None, ema=None,
              out=None, steps=0, perturb_std=None):
    training = optimizer is not None
    model.train(training)
    starts = epoch_order(cache.starts[split], epoch) if training else cache.starts[split]
    batches = math.ceil(len(starts) / batch_size)
    image_gen = np.random.default_rng(3000 + SEED + epoch)
    start_gen = torch.Generator(device=device).manual_seed(6000+SEED+epoch)
    obs_gen = torch.Generator(device=device).manual_seed(9000+SEED+epoch)
    sums = torch.zeros(4, dtype=torch.float32, device=device)
    n_arm = n_grip = 0
    start_time = monotonic()
    progress_time = 0.0
    with torch.set_grad_enabled(training):
        for b, first in enumerate(range(0, len(starts), batch_size), start=1):
            ids = starts[first:first+batch_size]
            n = len(ids)
            a_count = n * HORIZON * ARM_DIMS
            g_count = int(cache.valid[ids[:, None] + np.arange(HORIZON)].sum())
            jitter = jitter_parameters(image_gen) if training else None
            delta = None
            if training and perturb_std is not None:
                delta = torch.randn((n, ARM_DIMS), generator=start_gen, device=device) * perturb_std
                delta *= (torch.rand((n, 1), generator=start_gen, device=device) < 0.5)
            if training:
                for param in optimizer.param_groups:
                    param["lr"] = lr_at(steps, batches)
                optimizer.zero_grad(set_to_none=True)
            for j in range(0, n, microbatch):
                selection = slice(j, j+microbatch)
                rgb, history, state, prior, future, valid = cache.batch(ids[selection], device)
                perturb = delta[selection] if delta is not None else None
                anchor, labels = normalize_supervision(model, prior, future, perturb)
                obs = normalize_observation(model, state, group if training else "clean", obs_gen)
                with precision(device):
                    pred = model(rgb, history, obs, anchor, jitter)
                arm, grip = loss_sums(pred, labels, valid)
                if training:
                    (arm/a_count + grip/max(g_count, 1)).backward()
                with torch.no_grad():
                    raw_error = (model.denormalize(pred) - future).abs()
                    arm_mae = raw_error[:, :, :ARM_DIMS].sum()
                    grip_mae = (raw_error[:, :, ARM_DIMS] * valid).sum()
                    sums += torch.stack((arm, grip, arm_mae, grip_mae))
            n_arm += a_count
            n_grip += g_count
            if training:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                ema_step(ema, model)
                steps += 1
                elapsed = monotonic() - start_time
                if b == 1 or b == batches or elapsed >= progress_time + 30.0:
                    progress_time = elapsed
                    current = sums.detach().cpu().tolist()
                    status = dict(stage="training", observed_at=stamp(), group=group, epoch=epoch, epochs=EPOCHS,
                                  batch=b, batches=batches, steps=steps, elapsed_epoch_s=round(elapsed, 2),
                                  running_arm=current[0]/n_arm, running_gripper=current[1]/max(n_grip, 1))
                    json_write(out / "status.json", status)
    arm, grip, arm_mae, grip_mae = sums.detach().cpu().tolist()
    values = dict(arm=arm/n_arm, gripper=grip/max(1, n_grip),
                  joint_mae_deg=math.degrees(arm_mae/n_arm), gripper_mae_mm=grip_mae/max(1, n_grip),
                  valid_gripper_slots=n_grip, windows=len(starts), seconds=round(monotonic()-start_time, 3))
    values["score"] = values["arm"] + values["gripper"]
    if not all(math.isfinite(v) for v in values.values()):
        raise FloatingPointError(f"Non-finite {split} metrics")
    return values, steps


def smoke(model, cache, device, out, microbatch):
    start_time = monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    chosen = cache.starts["train"][:BATCH]
    raw = torch.as_tensor(cache.state[chosen], device=device)
    baseline = model.state_normalized(raw)
    # Ensure a masked observation is represented in the same tiny batch for all conditions.
    seed = SEED
    for candidate_seed in range(SEED, SEED + 16):
        trial = normalize_observation(model, raw, "zero", torch.Generator(device=device).manual_seed(candidate_seed))
        dropped = torch.nonzero(torch.any(trial[:, :ARM_DIMS] != baseline[:, :ARM_DIMS], dim=1)).flatten()
        if len(dropped):
            seed = candidate_seed
            break
    if not len(dropped):
        raise AssertionError("Smoke could not exercise whole-observation masking")
    dropped_row = int(dropped[0])
    sample = np.array([dropped_row] + [i for i in range(BATCH) if i != dropped_row])[:microbatch]
    img, inv, state, prior, target, valid = cache.batch(chosen[sample], device)
    anchor, labels = normalize_supervision(model, prior, target)
    if not torch.equal(prior, torch.as_tensor(cache.command[chosen[sample]-1], device=device)):
        raise AssertionError("Incorrect ODE anchor row")
    if not torch.allclose(model.denormalize(labels), target, rtol=1e-6, atol=1e-5):
        raise AssertionError("Incorrect supervised command rows")
    groups = {}
    model.train()
    for group in GROUPS:
        gen = torch.Generator(device=device).manual_seed(seed)
        modified = normalize_observation(model, raw, group, gen)
        changed = torch.any(modified[:, :ARM_DIMS] != baseline[:, :ARM_DIMS], dim=1)
        if not torch.equal(modified[:, ARM_DIMS], baseline[:, ARM_DIMS]):
            raise AssertionError("State treatment altered gripper feedback")
        if (group == "clean" and changed.any()) or (group == "zero" and not changed.any()):
            raise AssertionError(f"Invalid state treatment smoke for {group}")
        if group == "zero" and not torch.all(modified[changed, :ARM_DIMS] == 0):
            raise AssertionError("Dropout is not normalized whole-observation masking")
        if group == "noise":
            radians = (modified[:, :ARM_DIMS]-baseline[:, :ARM_DIMS]) * model.state_scale[:ARM_DIMS]
            if not changed.all() or radians.abs().max() > math.radians(0.6001):
                raise AssertionError("Joint observation noise exceeds its clip")
        model.zero_grad(set_to_none=True)
        with precision(device):
            pred = model(img, inv, modified[sample], anchor)
        if pred.shape != (len(state), HORIZON, 7) or not torch.isfinite(pred).all():
            raise AssertionError("Incorrect rollout shape or non-finite prediction")
        arm, grip = loss_sums(pred, labels, valid)
        loss = arm/(len(state)*HORIZON*ARM_DIMS) + grip/valid.sum().clamp_min(1)
        loss.backward()
        gradients = [float(branch.backbone[0].weight.grad.norm()) for branch in model.encoders]
        if not math.isfinite(float(loss.detach())) or any(not math.isfinite(g) or g <= 0 for g in gradients):
            raise AssertionError("Smoke did not backpropagate through both camera branches")
        if not torch.equal(anchor, normalize_supervision(model, prior, target)[0]):
            raise AssertionError("State treatments altered the ODE anchor")
        mask = valid.clone()
        mask[0, -1] = False
        replacement = labels.clone()
        replacement[:, :, -1][~mask] += 100
        if not torch.equal(loss_sums(pred, labels, mask)[1], loss_sums(pred, replacement, mask)[1]):
            raise AssertionError("Masked gripper slots affect loss")
        groups[group] = dict(loss=float(loss.detach()), changed_obs_windows_in_32=int(changed.sum()),
                             camera_stem_grad_norm=gradients)
    model.zero_grad(set_to_none=True)
    history = cache.images[chosen[:1, None] + np.arange(1-HISTORY, 1)]
    model.eval()
    prediction = predict_raw(model, history, cache.state[chosen[:1]], cache.command[chosen[:1]-1])
    with TemporaryDirectory(prefix="i1-smoke-", dir=out) as tmp:
        ckpt = Path(tmp) / "weights.pt"
        checkpoint_write(ckpt, {"ema": model.state_dict()})
        reloaded = load_model(ckpt, cache.metadata, device)
        restored = predict_raw(reloaded, history, cache.state[chosen[:1]], cache.command[chosen[:1]-1])
    max_diff = float(np.max(np.abs(prediction-restored)))
    if not np.allclose(prediction, restored, rtol=1e-5, atol=1e-5):
        raise AssertionError(f"Checkpoint readback mismatch: {max_diff}")
    result = dict(stage="smoke_passed", observed_at=stamp(), windows=len(state), group_checks=groups,
                  verified_rollout_shape=list(prediction.shape), checkpoint_max_abs_delta=max_diff,
                  seconds=round(monotonic()-start_time, 3),
                  peak_gpu_mib=(round(torch.cuda.max_memory_allocated(device)/2**20, 1) if device.type == "cuda" else None))
    json_write(out / "smoke.json", result)
    print(json.dumps(result), flush=True)


def train(model, cache, group, device, out, microbatch, weights):
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = make_optimizer(model, device)
    perturb = cache.motion_scales()
    plan = dict(group=group, epochs=EPOCHS, schedule_epochs=SCHEDULE_EPOCHS, batch_size=BATCH, microbatch=microbatch,
                learning_rate=LR, warmup_steps=WARMUP, seed=SEED, ema_decay=EMA_DECAY, cache=cache.signature,
                imagenet_weights_sha256=file_hash(weights), integration_gain=INTEGRATION_GAIN,
                perturb_probability=0.5, perturb_std_rad=perturb.tolist(), perturb_decay=CONTRACTION,
                history=HISTORY, horizon=HORIZON, cadence_hz=30, optimizer="AdamW", weight_decay=1e-4,
                noise_std_deg=0.22, noise_clip_deg=0.60, zero_probability=0.10,
                image_shape=[144, 192], views=["overhead", "wrist"], solver="RK4", field_width=512,
                arm_loss="normalized_path_mse", jaw_loss="normalized_masked_smooth_l1_beta_0.1",
                batches_per_epoch=math.ceil(len(cache.starts["train"])/BATCH),
                windows={name: len(index) for name, index in cache.starts.items()})
    history, best, steps = [], float("inf"), 0
    best_epoch = 0
    latest = out / "latest.pt"
    plan_path = out / "protocol.json"
    if plan_path.is_file() and json.loads(plan_path.read_bytes()) != plan:
        raise ValueError("Refusing to resume altered training protocol")
    if latest.is_file():
        record = torch.load(latest, map_location="cpu", weights_only=True)
        if record["protocol"] != plan:
            raise ValueError("Refusing to resume mismatched checkpoint")
        model.load_state_dict(record["model"])
        ema.load_state_dict(record["ema"])
        optimizer.load_state_dict(record["optimizer"])
        history, steps, best, best_epoch = record["history"], record["steps"], record["best"], record["best_epoch"]
        if len(history) == best_epoch:
            best_path = out / "best.pt"
            installed = torch.load(best_path, map_location="cpu", weights_only=True)["epoch"] if best_path.is_file() else None
            if installed != best_epoch:
                checkpoint_write(best_path, {"ema": ema.state_dict(), "protocol": plan, "epoch": best_epoch, "score": best})
    json_write(plan_path, plan)
    elapsed_s = monotonic()
    for epoch in range(len(history)+1, EPOCHS+1):
        train_row, steps = run_epoch(model, cache, "train", epoch, BATCH, microbatch, device, group=group,
                                    optimizer=optimizer, ema=ema, out=out, steps=steps,
                                    perturb_std=torch.as_tensor(perturb, device=device))
        val_row, _ = run_epoch(ema, cache, "val", epoch, BATCH, microbatch, device)
        row = dict(epoch=epoch, steps=steps, train=train_row, val=val_row)
        history.append(row)
        improved = val_row["score"] < best
        if improved:
            best, best_epoch = val_row["score"], epoch
        weights_record = {"ema": ema.state_dict(), "protocol": plan, "epoch": epoch, "score": val_row["score"]}
        if improved or epoch in MILESTONES or epoch % 5 == 0:
            checkpoint_write(latest, dict(weights_record, model=model.state_dict(), optimizer=optimizer.state_dict(),
                                          steps=steps, history=history, best=best, best_epoch=best_epoch))
        if improved:
            checkpoint_write(out / "best.pt", weights_record)
        if epoch in MILESTONES:
            checkpoint_write(out / f"ema_{epoch:03d}.pt", weights_record)
        json_write(out / "history.json", history)
        status = dict(stage="epoch_complete", observed_at=stamp(), group=group, epochs=EPOCHS,
                      best_epoch=best_epoch, best_score=best, **row)
        json_write(out / "status.json", status)
        print(json.dumps(status), flush=True)
    final = dict(stage="complete", observed_at=stamp(), group=group, epochs=len(history), steps=steps,
                 best_epoch=best_epoch, best_score=best, seconds_this_invocation=round(monotonic()-elapsed_s, 2),
                 latest_sha256=file_hash(latest), best_sha256=file_hash(out / "best.pt"),
                 final_ema_sha256=file_hash(out / "ema_050.pt"))
    json_write(out / "status.json", final)
    print(json.dumps(final), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--imagenet-weights", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.microbatch < 1 or args.microbatch > BATCH or BATCH % args.microbatch:
        parser.error("--microbatch must be a positive divisor of the matched batch size (32)")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
    weights = args.imagenet_weights or Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"
    if not weights.is_file():
        parser.error("ImageNet ResNet-18 checkpoint not found; supply --imagenet-weights")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache = Cache(args.cache)
    model = I1Policy(cache.metadata, weights=weights).to(device=device, memory_format=torch.channels_last)
    if args.smoke:
        smoke(model, cache, device, args.out, args.microbatch)
    else:
        train(model, cache, args.group, device, args.out, args.microbatch, weights)


if __name__ == "__main__":
    main()
