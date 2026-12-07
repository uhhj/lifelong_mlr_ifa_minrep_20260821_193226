"""Select an I1 EMA using validation data, then replay its fixed choice on val and test.

Use: python -B evaluate_v3.py RUN A|B|C [--final] [--camera FILE] [--device cuda]
Requires the frozen v2 evaluate.py, model.py, train.py and v3 cache. No robot I/O.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import evaluate as ev
from train import load_model


MODES = ("reset", "recursive", "rate30")
SLOTS = 8
METHOD = {
    "inputs": "Archived paired RGB histories plus measured feedback. Start at measured q0.",
    "anchors": "reset: expert previous target. recursive: own prior endpoint. rate30: last simulated target at 0.8 deg/slot per axis.",
    "segments": "Disjoint 8-slot blocks. At gaps wait for 8 fresh frames and restart at the expert previous target. No terminal padding.",
    "startup": "A valid real prefix supplies the first 7 images per view. No artificial static images.",
    "geometry": "Nominal PiPER DH and B1 tip. Distances are predicted-vs-expert target discrepancies, not physical misses.",
    "approach": "From first measured z<=45 mm until 20 samples later or first sustained measured close, whichever comes first. Fixed expert time interval and start-pose wrist axis for all predictions.",
    "gripper": "Raw <50 mm maps to closed. Score one-slot intent and three-slot persistence separately. The head shares images and q in all three modes.",
    "scope": "Historical replay with fixed observations. The rate30 proxy does not reproduce P0 scheduling or actuator feedback.",
}
RULE = ["median episode mean recursive endpoint error, blocks 2-5 (mm)",
        "worst corresponding episode mean (mm)", "wrong or stationary J4 on nontrivial first blocks",
        "median first-block endpoint error (mm)", "unmatched events within 8 frames (binary50, three slots)",
        "premature sustained carry openings", "earlier epoch"]


def read(path):
    return json.loads(path.read_bytes())


def rounded(value):
    return np.round(np.asarray(value, dtype=np.float64), 5).tolist()


def med(seq):
    return rounded(np.median(seq, axis=0)) if len(seq) else None


def save_new(path, data):
    if path.exists():
        if read(path) != data:
            raise RuntimeError(f"Existing {path.name} differs. Preserve the original result.")
        return
    ev.save(path, data)


class Cache:
    def __init__(self, root):
        self.root = root
        self.meta = read(root / "metadata.json")
        self.startup = read(root / "startup.json")
        if (self.meta['dataset_manifest_sha256'] != ev.SOURCE_SHA or
                self.meta['sampling_manifest_sha256'] != ev.SAMPLING_SHA or
                self.meta['camera_order'] != ['overhead', 'wrist'] or
                len(self.meta['episodes']) != 77 or len(self.startup) != 77):
            raise ValueError("Unexpected I1 cache or split")
        for name in ("state", "command", "images", "stamps_ns", "gap_after", "prefix", "gripper_valid"):
            setattr(self, name, np.load(root / (name + ".npy"), allow_pickle=False, mmap_mode="r"))
        if self.prefix.shape != (77, 7, 2, 3, 144, 192) or self.prefix.dtype != np.uint8:
            raise ValueError("Expected seven paired real RGB frames per eligible start")
        self.fingerprints = {n: ev.sha(root / n) for n in ("metadata.json", "startup.json")}

    def plan(self, split):
        plans = []
        for i, ep in enumerate(self.meta["episodes"]):
            if ep["split"] != split:
                continue
            record = self.startup[i]
            if ep["episode_id"] != record["episode_id"] or record["split"] != split:
                raise ValueError("Startup sidecar order mismatch")
            lo, hi = ep["start"], ep["stop"]
            gaps = self.gap_after[lo:hi]
            if not gaps[-1]:
                raise ValueError("Missing end-of-episode boundary")
            eligible = record["status"] == "eligible"
            n = record["max_continuous_blocks_capped_at_5"]
            sections = []
            begin = 0
            for end in (np.flatnonzero(gaps) + 1).tolist():
                first = begin if begin == 0 and eligible else begin + 7
                bases = tuple(range(first, end - 7, 8))
                if bases:
                    sections.append(bases)
                begin = end
            if not sections or bool(n) != eligible or (eligible and (sections[0][0] != 0 or len(sections[0]) < n)):
                raise ValueError("Gap mask or startup status disagrees with the sidecar")
            plans.append(dict(id=ep["episode_id"], row=i, lo=lo, hi=hi, n=n, sections=sections))
        counts = (len(plans), sum(p["n"] > 0 for p in plans), sum(p["n"] == 5 for p in plans))
        if counts != {"val": (8, 7, 6), "test": (8, 8, 8)}[split]:
            raise ValueError(f"Unexpected {split} startup support {counts}")
        return plans

    def history(self, plan, t):
        row = plan["lo"] + t
        if t == 0:
            if not plan["n"]:
                raise ValueError("Unverified prefix")
            return np.concatenate((self.prefix[plan["row"]], self.images[row:row+1]))
        return self.images[row-7:row+1]


@torch.inference_mode()
def rollout(model, cache, plans, batch):
    """Encode the visual histories once, then jointly integrate all three anchor choices."""
    device = model.state_center.device
    segments, starts = [], []
    for k, plan in enumerate(plans):
        for seq in plan["sections"]:
            segments.append(tuple(range(len(starts), len(starts) + len(seq))))
            starts.extend((k, t) for t in seq)
    code = []
    for b in range(0, len(starts), batch):
        slots = starts[b:b+batch]
        pixels = np.stack([cache.history(plans[k], t) for k, t in slots])
        x = torch.as_tensor(pixels, device=device).flatten(0, 1)
        hist = torch.arange(len(slots)*8, device=device).reshape(len(slots), 8)
        code.append(model.encode(x, hist))
    z = torch.cat(code)
    rows = np.array([plans[k]["lo"] + t for k, t in starts])
    feedback = torch.as_tensor(cache.state[rows], device=device)
    obs = model.state_normalized(feedback)
    jaws = model.gripper(torch.cat((z, obs), dim=-1)) * model.command_scale[6] + model.command_center[6]
    # Never inspect a previous episode's last row, including when t is zero.
    previous = np.stack([cache.command[row-1, :6] if t else cache.state[row, :6]
                         for (_, t), row in zip(starts, rows)])
    anchors = torch.as_tensor(previous, device=device)
    stream = torch.empty((len(starts), 3, 8, 6), device=device, dtype=anchors.dtype)
    center, scale = model.command_center[:6], model.command_scale[:6]
    for block in range(max(map(len, segments))):
        active = [s for s in segments if block < len(s)]
        ix = torch.tensor([s[block] for s in active], device=device)
        teacher = anchors[ix]
        if block:
            before = torch.tensor([s[block-1] for s in active], device=device)
            origins = torch.cat((teacher[:, None, :], stream[before, 1:, -1, :]), dim=1)
        else:
            origins = teacher[:, None, :].expand(-1, 3, -1)
        scaled = ((origins - center) / scale).reshape(-1, 6)
        field = model.integrate(scaled, obs[ix].repeat_interleave(3, 0), z[ix].repeat_interleave(3, 0))
        target = (field * scale + center).reshape(len(active), 3, 8, 6)
        if not block:
            torch.testing.assert_close(target[:, 0], target[:, 1], rtol=1e-5, atol=1e-6)
        limited = origins[:, 2]
        for step in range(8):
            limited = limited + (target[:, 2, step] - limited).clamp(-np.deg2rad(.8), np.deg2rad(.8))
            target[:, 2, step] = limited
        stream[ix] = target
    arms, width = stream.cpu().numpy(), jaws.cpu().numpy()
    if not np.isfinite(arms).all() or not np.isfinite(width).all():
        raise FloatingPointError("Non-finite replay")
    paths = [(np.full((3, p["hi"]-p["lo"], 6), np.nan), np.full(p["hi"]-p["lo"], np.nan))
             for p in plans]
    for j, (k, t) in enumerate(starts):
        paths[k][0][:, t:t+8] = arms[j]
        paths[k][1][t:t+8] = width[j]
    return paths


def binary_events(width, valid, gaps, confirm):
    closes = ev.runs(valid & (width < 50), gaps, minimum=confirm)
    opens = ev.runs(valid & (width >= 50), gaps, minimum=confirm)
    close = closes[0][0] if closes else None
    opened = next((a for a, _ in opens if close is not None and a >= close + confirm), None)
    return {"close": close, "release": opened}


def timing(jaw, target, valid, gaps, stamps, confirm):
    coverage = valid & np.isfinite(jaw)
    ref = binary_events(target, valid, gaps, confirm)
    pred = binary_events(jaw, coverage, gaps, confirm)
    result = {"phases": {}, "sustained_open_during_expert_carry": None}
    for phase in ("close", "release"):
        a, b = ref[phase], pred[phase]
        row = dict(expert_row=a, predicted_row=b)
        if a is None:
            row["status"] = "no_clean_expert_event"
        elif not coverage[a:a+confirm].all():
            row["status"] = "expert_event_outside_covered_clean_rows"
        elif b is None:
            row["status"] = "missed"
        else:
            row.update(status="timed", offset_frames=b-a, offset_ms=rounded((stamps[b]-stamps[a])/1e6))
        result["phases"][phase] = row
    if None not in ref.values():
        # Report a re-opening only after a model close. Late and missing closes have their own metric.
        begin = max(ref["close"] + confirm, pred["close"] + confirm) if pred["close"] is not None else None
        if begin is not None and begin < ref["release"]:
            sl = slice(begin, ref["release"])
            if coverage[sl].any():
                result["sustained_open_during_expert_carry"] = bool(
                    ev.runs(coverage[sl] & (jaw[sl] >= 50) & (target[sl] < 50), gaps[sl], minimum=3))
    return result


def wrist_left(q, camera):
    if camera is None:
        return None
    origin = ev.pose_mm(q, (0, 0, 0))
    rotation = np.stack([ev.pose_mm(q, v)-origin for v in np.eye(3)], axis=-1)
    axes = rotation @ np.asarray(camera["R"])
    ray = axes @ np.array([35/camera["f"], 135/camera["f"], 1.])
    x = axes[:2, 0]-ray[:2]*(axes[2, 0]/ray[2])
    return -x / np.linalg.norm(x)


def approach(q, ref_xyz, xyz, covered, gap, camera, close):
    """Use the same interval of the expert approach for all models."""
    limit = len(q) if close is None else min(len(q), close + 25)
    contact = ev.contact_row(q[:, 6], 0, limit)
    if contact is None:
        return dict(status="no_close_feedback")
    crosses = np.flatnonzero(ev.pose_mm(q[:contact+1, :6])[:, 2] <= 45)
    if not len(crosses):
        return dict(status="no_45mm_crossing")
    start = int(crosses[0])
    end = min(contact, start + 20)
    if end <= start or not covered[start:end+1].all() or gap[start:end].any():
        return dict(status="insufficient_contiguous_coverage")
    axis = wrist_left(q[start, :6], camera)
    def shift(path):
        d = path[end] - path[start]
        return dict(horizontal_mm=rounded(np.linalg.norm(d[:2])), descent_mm=rounded(-d[2]),
                    left_mm=rounded(d[:2] @ axis) if axis is not None else None)
    result = dict(status="measured", intervals=end-start, expert=shift(ref_xyz))
    for k, mode in enumerate(MODES):
        result[mode] = shift(xyz[k])
        delta = (xyz[k, end]-xyz[k, start])-(ref_xyz[end]-ref_xyz[start])
        result[mode].update(horizontal_vector_error_mm=rounded(np.linalg.norm(delta[:2])),
                            descent_abs_error_mm=rounded(abs(delta[2])))
    return result

def metrics(cache, p, arms, jaw, camera):
    region = slice(p["lo"], p["hi"])
    q = cache.state[region]
    targets = cache.command[region]
    valid = cache.gripper_valid[region]
    stamps = cache.stamps_ns[region]
    gap = cache.gap_after[region]
    covered = np.isfinite(jaw)
    xyz = ev.pose_mm(arms)
    reference = ev.pose_mm(targets[:, :6].astype(np.float64))
    dist = np.linalg.norm(xyz - reference, axis=-1)
    abs_deg = np.abs(np.rad2deg(arms - targets[None, :, :6]))
    # Gripper is independent of arm anchors for fixed observation histories.
    events = {str(n): timing(jaw, targets[:, 6], valid, gap, stamps, n) for n in (1, 3)}
    close, release = [events["3"]["phases"][phase]["expert_row"] for phase in ("close", "release")]
    rec = dict(episode=p["id"], frames=len(q), covered=int(covered.sum()),
               restarts_after_gaps=sum(t[0] >= 7 and bool(gap[:t[0]].any()) for t in p["sections"]),
               start_blocks=p["n"], events=events, phases={},
               at_45mm=approach(q, reference, xyz, covered, gap, camera, close))
    # Each phase is evaluated only on the covered rows, restarting after every discontinuity.
    if close is not None and release is not None:
        for label, lo, hi in (("pickup", 0, close+1), ("carry", close+1, release), ("release", release, len(q))):
            ix = np.flatnonzero(covered[lo:hi])+lo
            if len(ix):
                rec["phases"][label] = dict(covered=len(ix), total=hi-lo, **{
                    name: dict(median_mm=med(dist[k, ix]), joint_mae_deg=rounded(abs_deg[k, ix].mean()))
                    for k, name in enumerate(MODES)})
    if not p["n"]:
        return rec
    ref = float(np.degrees(targets[7, 3]-q[0, 3]))
    pred = float(np.degrees(arms[1, 7, 3]-q[0, 3]))
    rec["first"] = dict(endpoint_mm=rounded(dist[1, 7]), j4_same=bool(ref*pred>0) if abs(ref)>.15 else None,
                        joint_mae_deg=rounded(abs_deg[1, :8].mean(axis=0)),
                        first16_joint_mae_deg=rounded(abs_deg[1, :16].mean(axis=0)) if p["n"]>=2 else None,
                        second_endpoint_mm=rounded(dist[1, 15]) if p["n"]>=2 else None)
    if p["n"] == 5:
        if not covered[:40].all() or gap[:39].any():
            raise ValueError("The five-block chain crosses a discontinuity")
        rec["five"] = {}
        for k, mode in enumerate(MODES):
            endpoints = dist[k, 7:40:8]
            d = xyz[k, 39]-ev.pose_mm(q[0, :6])
            rec["five"][mode] = dict(endpoint_mm=rounded(endpoints),
                mean_2_5_mm=rounded(np.mean(endpoints[1:])),
                horizontal_mm=rounded(np.linalg.norm(d[:2])), descent_mm=rounded(-d[2]))
        ref_move = reference[39]-ev.pose_mm(q[0, :6])
        rec["five"]["expert"] = dict(horizontal_mm=rounded(np.linalg.norm(ref_move[:2])),
                                     descent_mm=rounded(-ref_move[2]))
    return rec


def summary(records):
    first = [x["first"] for x in records if "first" in x]
    five = [x["five"] for x in records if "five" in x]
    direction = [x["j4_same"] for x in first if x["j4_same"] is not None]
    starts = dict(n=len(first), median_mm=med([x["endpoint_mm"] for x in first]),
                  p90_mm=rounded(np.percentile([x["endpoint_mm"] for x in first], 90)),
                  median_mae_by_joint_deg=med([x["joint_mae_deg"] for x in first]),
                  j4_supported=len(direction), j4_correct=sum(direction),
                  median_second_endpoint_mm=med([x["second_endpoint_mm"] for x in first if x["second_endpoint_mm"] is not None]),
                  median_mae_first16_deg=med([x["first16_joint_mae_deg"] for x in first if x["first16_joint_mae_deg"] is not None]))
    chains = dict(n=len(five))
    for mode in MODES:
        means = np.array([x[mode]["mean_2_5_mm"] for x in five])
        delta = means - np.array([x["reset"]["mean_2_5_mm"] for x in five])
        chains[mode] = dict(median_endpoint_mm=med([x[mode]["endpoint_mm"] for x in five]),
                            median_mean_2_5_mm=med(means), worst_mean_2_5_mm=rounded(means.max()),
                            median_increase_over_reset_mm=med(delta), worse_than_reset=int((delta>0).sum()))
    grips = {}
    for confirm in ("1", "3"):
        events = [x["events"][confirm] for x in records]
        grips[confirm] = ev.summarize_timing(events)
        grips[confirm]["carry_scored"] = sum(x["sustained_open_during_expert_carry"] is not None for x in events)
    moves = [x["at_45mm"] for x in records if x["at_45mm"]["status"]=="measured"]
    approach_stats = dict(scored=len(moves))
    for key in (*MODES, "expert"):
        keys = ("horizontal_mm", "descent_mm", "left_mm")
        if key != "expert":
            keys += ("horizontal_vector_error_mm", "descent_abs_error_mm")
        approach_stats[key] = {k: med([x[key][k] for x in moves if x[key][k] is not None]) for k in keys}
    phases = {}
    for phase in ("pickup", "carry", "release"):
        rows = [x["phases"][phase] for x in records if phase in x["phases"]]
        phases[phase] = dict(scored=len(rows), **{
            mode: {item: med([x[mode][item] for x in rows]) for item in ("median_mm", "joint_mae_deg")}
            for mode in MODES})
    return dict(episodes=len(records), covered=sum(x["covered"] for x in records),
                frames=sum(x["frames"] for x in records), restarts_after_gaps=int(sum(x["restarts_after_gaps"] for x in records)),
                first=starts, five=chains, binary50=grips, at_45mm=approach_stats, phases=phases)


def evaluate_split(cache, split, model, batch, camera):
    plans = cache.plan(split)
    paths = rollout(model, cache, plans, batch)
    outcomes = [metrics(cache, p, *path, camera) for p, path in zip(plans, paths)]
    return dict(summary=summary(outcomes), outcomes=outcomes)


def candidate(epoch, checkpoint, result):
    s = result["summary"]
    first = s["first"]
    chain = s["five"]["recursive"]
    grip = s["binary50"]["3"]
    outside = sum(grip[k]["scored"]-grip[k]["within_8_frames"] for k in ("close", "release"))
    rank = [chain["median_mean_2_5_mm"], chain["worst_mean_2_5_mm"],
            first["j4_supported"]-first["j4_correct"], first["median_mm"],
            outside, grip["sustained_open_during_expert_carry"], epoch]
    return dict(epoch=epoch, checkpoint=checkpoint.name, sha256=ev.sha(checkpoint),
                rank=rank, val=s, val_mean_2_5_mm={x["episode"]:x["five"]["recursive"]["mean_2_5_mm"]
                                                for x in result["outcomes"] if "five" in x})


def select(candidates):
    best = min(candidates, key=lambda x: x["rank"])
    loo = {}
    for episode in best["val_mean_2_5_mm"]:
        def reduced(x):
            keep = [v for k,v in x["val_mean_2_5_mm"].items() if k != episode]
            return (med(keep), max(keep), x["epoch"])
        loo[episode] = min(candidates, key=reduced)["epoch"]
    return dict(selected_epoch=best["epoch"], selected_checkpoint=best["checkpoint"],
                selected_sha256=best["sha256"], rank_order=RULE, candidates=candidates,
                leave_one_out_primary_then_worst_epoch=loo,
                leave_one_out_agreement=sum(v == best["epoch"] for v in loo.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("group", choices=("A", "B", "C"))
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--camera", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", default=8, type=int)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("Batch must be positive")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    root = args.run.resolve()
    group = root / args.group
    cache = Cache(root / "cache")
    cam_path = args.camera or root.parent.parent / "agilex_data_tools/piper_test_console_pika_b1_full_v1/wrist_camera.json"
    camera = read(cam_path) if args.camera is not None or cam_path.is_file() else None
    protocol = dict(group=args.group, cache=cache.fingerprints, camera_sha256=ev.sha(cam_path) if camera else None,
                    evaluation_sha256=ev.sha(Path(__file__)), evaluation_method=METHOD, precision="fp32")
    selection_path = group / "selection.json"
    if not args.final:
        epochs = [5, 10, 20, 35, 50] if args.group=="A" else list(range(5, 51, 5))
        candidates = []
        for epoch in epochs:
            path = group / f"ema_{epoch:03d}.pt"
            model = load_model(path, cache.meta, args.device)
            val = evaluate_split(cache, "val", model, args.batch, camera)
            del model
            item = candidate(epoch, path, val)
            candidates.append(item)
            print(json.dumps(dict(group=args.group, epoch=epoch, val_rank=item["rank"])), flush=True)
        selection = dict(**protocol, **select(candidates))
        save_new(selection_path, selection)
        print(json.dumps(dict(group=args.group, selected_epoch=selection["selected_epoch"])), flush=True)
        return

    selection = read(selection_path)
    if any(selection[k] != v for k, v in protocol.items()):
        raise ValueError("Selection and final protocols differ")
    if select(selection["candidates"])["selected_sha256"] != selection["selected_sha256"]:
        raise ValueError("Checkpoint was not the validation choice")
    path = group / f"ema_{selection['selected_epoch']:03d}.pt"
    if path.name != selection["selected_checkpoint"] or ev.sha(path) != selection["selected_sha256"]:
        raise ValueError("Selected model changed")
    model = load_model(path, cache.meta, args.device)
    val = evaluate_split(cache, "val", model, args.batch, camera)
    previous = next(c for c in selection["candidates"] if c["epoch"] == selection["selected_epoch"])
    recheck = candidate(selection["selected_epoch"], path, val)
    if not np.allclose(previous["rank"], recheck["rank"], rtol=1.e-4, atol=.01):
        raise ValueError("Selected validation scores failed to reproduce")
    test = evaluate_split(cache, "test", model, args.batch, camera)
    final = dict(**protocol, selection_sha256=ev.sha(selection_path),
                 selected_epoch=selection["selected_epoch"], selected_sha256=selection["selected_sha256"],
                 selected_checkpoint=path.name, val=val, test=test)
    save_new(group / "acceptance.json", final)
    print(json.dumps(dict(group=args.group, epoch=selection["selected_epoch"],
                          validation=val["summary"]["five"], historical_test=test["summary"]["five"])), flush=True)


if __name__ == "__main__":
    main()
