"""Classify the original training windows and rerun the frozen trainer with one sampling change."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

MANIFEST = "130b51e723fe9839ed6986f0d9bcc7b8035e49ffe103cd8847b837607e1227b9"
TRAINER = "31fc393c546c2f67156c139c75cc295e9abca5fddbd175d4a075dfb66ab65285"
DIRECTIONS = ("left", "right", "near", "far")


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), bytes()):
            digest.update(chunk)
        return digest.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def table_axes(work):
    geometry = read(work / "offline_diagnostics/b1_vision_contrasts_20261124/final.json")["geometry"]
    right, near = np.asarray(geometry["table_map"], dtype=float)[:2]
    right = right / np.linalg.norm(right)
    near = near - (near @ right) * right
    return np.stack([right, near / np.linalg.norm(near)])


def direction(displacement, axes):
    right, near = axes @ displacement[:2]
    if abs(right) >= abs(near):
        return "right" if right > 0 else "left"
    return "near" if near > 0 else "far"


def import_archived_inputs():
    # The first six argv items have the same positions as the frozen parity audit.
    sys.path.insert(0, sys.argv[8])
    import inputs
    return inputs


def prepare():
    inputs = import_archived_inputs()
    out = Path(__file__).resolve().parent
    assert sha(inputs.root / "selection.json") == MANIFEST
    _, station, _ = inputs.init()
    axes = table_axes(inputs.work)
    cache = inputs.cache
    stamps = np.load(cache / "stamps_ns.npy")
    feedback = np.load(cache / "state.npy")
    commands = np.load(cache / "command.npy")
    episodes = read(cache / "metadata.json")["episodes"]
    assert len(episodes) == 50 and len(feedback) == len(commands) == len(stamps) == 9731
    tips = inputs.xyz(station, feedback)
    targets = inputs.xyz(station, commands)
    previous = read(Path(sys.argv[8]) / "training_control.json")["episodes"]
    results, selected, descent = {}, [], []
    for ep in episodes:
        start, stop = ep["start"], ep["stop"]
        jaw = commands[start:stop, 6]
        measured = feedback[start:stop, 6]
        crosses = np.flatnonzero((jaw[:-1] > 55) & (jaw[1:] <= 55)) + 1
        c = int(crosses[0]) if len(crosses) else None
        contact = None if c is None else next(
            (i for i in range(max(0, c-6), len(jaw)-2) if np.all(measured[i:i+3] <= 49)), None
        )
        counts, grid, label_reverses = Counter(), Counter(), Counter()
        grid_keys = {}
        if contact is not None:
            goal = tips[start+contact, :2]
            for offset in range(7, min(c-7, stop-start-8)):
                i = start+offset
                clock = np.diff(stamps[i-7:i+9])
                if jaw[offset:offset+8].min() <= 55 or clock.min() <= 0 or clock.max() > 70_000_000:
                    continue
                phase = inputs.classify(tips[i], tips[i+8], goal, min(measured[offset], measured[offset+8]))
                on_grid = (c-8-offset) % 8 == 0
                if phase in ("correct", "descend") and on_grid:
                    grid_keys[offset] = phase
                if phase == "descend":
                    descent.append(i)
                if phase != "correct":
                    continue
                delta = tips[i+8]-tips[i]
                label = direction(delta, axes)
                counts[label] += 1
                grid[label] += int(on_grid)
                label_reverses[label] += int(delta[:2] @ (targets[i+7]-tips[i])[:2] <= 0)
                selected.append(i)
        assert grid_keys == {r["t"]: r["phase"] for r in previous[ep["id"]]["windows"]}, ep["id"]
        results[ep["id"]] = {
            "trajectory_frames": stop-start, "has_grasp_reference": contact is not None,
            "correction_windows": dict(counts), "nonoverlapping_correction_windows": dict(grid),
            "command_nonpositive": dict(label_reverses),
        }
    hist = {}
    for label in DIRECTIONS:
        hist[label] = {
            "episodes": sum(e["correction_windows"].get(label, 0) > 0 for e in results.values()),
            "windows": sum(e["correction_windows"].get(label, 0) for e in results.values()),
            "episodes_nonoverlapping": sum(e["nonoverlapping_correction_windows"].get(label, 0) > 0 for e in results.values()),
            "windows_nonoverlapping": sum(e["nonoverlapping_correction_windows"].get(label, 0) for e in results.values()),
            "command_nonpositive": sum(e["command_nonpositive"].get(label, 0) for e in results.values()),
        }
    n = len(feedback)
    assert len(selected) == len(set(selected)) and len(descent) == len(set(descent))
    assert not set(descent).intersection(selected) and 2*len(selected)+len(descent) <= n
    write(out / "sampling_indices.json", {"correction": selected, "descent": descent})
    audit = {
        "manifest_sha256": MANIFEST, "trainer_sha256": TRAINER, "axes_base_xy": axes.tolist(),
        "episode_count": len(episodes), "grasp_references": sum(e["has_grasp_reference"] for e in results.values()),
        "episodes_with_correction": sum(bool(e["correction_windows"]) for e in results.values()),
        "rows_per_epoch": n, "baseline_correction_draws": len(selected), "candidate_correction_draws": 2*len(selected),
        "descent_draws_unchanged": len(descent), "by_direction": hist, "episodes": results,
        "index_sha256": sha(out / "sampling_indices.json"),
    }
    write(out / "coverage.json", audit)
    print(json.dumps({k:v for k,v in audit.items() if k != "episodes"}), flush=True)


def train(base, out):
    import torch

    assert sha(base / "selection.json") == MANIFEST
    source = base / "code/train_task.py"
    assert sha(source) == TRAINER
    index = out / "sampling_indices.json"
    assert sha(index) == read(out / "coverage.json")["index_sha256"]
    windows = read(index)
    protected = np.zeros(9731, dtype=bool)
    protected[windows["correction"] + windows["descent"]] = True
    protected = torch.from_numpy(protected).cuda()
    extra = torch.tensor(windows["correction"], dtype=torch.long, device="cuda")
    totals = {}
    target_mask = torch.zeros_like(protected)
    target_mask[extra] = True

    def resample(ids, epoch):
        # The original permutation already randomizes the donor positions.
        # A separate per-epoch RNG keeps augmentation and initialization draws unchanged.
        donors = (~protected[ids]).nonzero().flatten()[:len(extra)]
        assert len(donors) == len(extra)
        generator = torch.Generator(device=ids.device).manual_seed(420000+epoch)
        ids[donors] = extra[torch.randperm(len(extra), device=ids.device, generator=generator)]
        assert len(ids) == len(protected)
        assert int(target_mask[ids].sum()) == 2*len(extra)
        assert int((protected & ~target_mask)[ids].sum()) == len(windows["descent"])
        totals[str(epoch)] = {"draws": len(ids), "correction": 2*len(extra), "descent": len(windows["descent"])}
        log = out / "draws.json"
        write(log, {**(read(log) if log.exists() else {}), **totals})
        return ids

    sys.path.insert(0, str(base / "code"))
    line = '        ids=torch.randperm(frames.n, device="cuda")'
    script = source.read_text()
    assert script.count(line) == 1
    scope = {"__name__": "archived_trainer", "resample": resample}
    exec(compile(script.replace(line, line+"\n        ids = resample(ids, epoch)"), str(source), "exec"), scope)
    scope["main"](base / "ode_cache", out / "run", "B1")


if __name__ == "__main__":
    if sys.argv[-1] == "prepare":
        prepare()
    else:
        assert sys.argv[-1] == "train"
        train(Path(sys.argv[1]), Path(__file__).resolve().parent)
