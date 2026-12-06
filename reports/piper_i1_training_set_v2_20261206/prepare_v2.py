"""Create and verify a separate I1 export with frame and window annotations."""

import argparse
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

REPORTS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPORTS / "piper_i1_training_set_20261206"), str(REPORTS / "piper_i1_video_followup_20261206")]
import prepare_training as base
from inspect_training import GRIP_QUIET_MM, JOINT_QUIET_DEG, MANIFEST, QUIET_S, spans


NAME = "I1_20261206_77_v2"
SHORTER_EPISODE = "20261206_223332_882440"
HORIZON = 8
GAP_NS = 50_000_000
GRIP_GAP_MM = 15.0


def window_masks(quiet_start, gap_after, horizon=HORIZON):
    """Return masks indexed by start row, with no padding or cross-episode windows."""
    n = len(quiet_start)
    if horizon < 1 or len(gap_after) != n - 1:
        raise ValueError("Invalid horizon or gap array")
    complete = np.arange(n) + horizon <= n
    starts = np.flatnonzero(complete)
    crossed = np.zeros(n, dtype=bool)
    prefix = np.r_[0, np.cumsum(gap_after)]
    crossed[starts] = prefix[starts + horizon - 1] != prefix[starts]
    return complete, crossed, complete & ~quiet_start & ~crossed


def gripper_flags(t, target_mm, feedback_mm):
    """Mark negative goals and sustained open-jaw tracking differences after placement."""
    flags = (target_mm < 0).astype(np.uint8)
    direction = np.sign(target_mm[-1] - feedback_mm[-1])
    lo = hi = np.array([target_mm[-1], feedback_mm[-1]])
    first = len(t)
    for i in range(len(t) - 1, -1, -1):
        pair = np.array([target_mm[i], feedback_mm[i]])
        lo = np.minimum(lo, pair)
        hi = np.maximum(hi, pair)
        if direction * (pair[0] - pair[1]) < GRIP_GAP_MM or np.any(hi - lo > GRIP_QUIET_MM):
            break
        first = i
    if first < len(t) and t[-1] - t[first] >= QUIET_S:
        flags[first:] |= np.uint8(2)
    return flags


def annotation(alignment):
    rows = list(map(json.loads, alignment.splitlines()))
    stamp = np.array([r["sample_monotonic_ns"] for r in rows], dtype=np.int64)
    t = (stamp - stamp[0]) / 1e9
    dt = np.diff(stamp)
    jumps = np.array([np.diff([row["cameras"][role]["sequence"] for row in rows])
                      for role in ("overhead", "wrist")])
    base.require(np.all(dt > 0) and np.all(jumps > 0), "Non-increasing training timestamps or sequences")
    gap_after = (dt > GAP_NS) | np.any(jumps > 1, axis=0)
    target, feedback = [np.array([[*np.rad2deg(r[key]["joints_rad"]), r[key]["gripper_mm"]] for r in rows])
                        for key in ("target", "feedback")]
    quiet_start = np.zeros(len(rows), dtype=bool)
    quiet_spans = spans(t, target, feedback)
    for section in quiet_spans:
        begin, end = section["rows"]
        quiet_start[begin:end+1] = True
    full_window, cross_gap_window, sample_start = window_masks(quiet_start, gap_after)
    grip = gripper_flags(t, target[:, 6], feedback[:, 6])
    arrays = dict(quiet_start=quiet_start, gap_after=gap_after, full_window=full_window,
                  cross_gap_window=cross_gap_window, sample_start=sample_start, gripper_flags=grip)
    counts = dict(quiet_rows=int(quiet_start.sum()), quiet_spans=len(quiet_spans),
                  gap_edges=int(gap_after.sum()), long_time_edges=int((dt > GAP_NS).sum()),
                  camera_sequence_edges=int(np.any(jumps > 1, axis=0).sum()),
                  complete_windows=int(full_window.sum()), quiet_windows=int((full_window & quiet_start).sum()),
                  cross_gap_windows=int(cross_gap_window.sum()),
                  quiet_and_cross_gap_windows=int((quiet_start & cross_gap_window).sum()),
                  eligible_windows=int(sample_start.sum()), negative_grip_rows=int(((grip & 1) != 0).sum()),
                  terminal_grip_gap_rows=int(((grip & 2) != 0).sum()))
    return arrays, counts


def write_sampling(collection, native_manifest, manifest_sha, write):
    masks = collection / "sampling"
    if write:
        masks.mkdir()
    expected_names = {f"{e['episode_id']}.npz" for e in native_manifest["episodes"]}
    ledger = []
    for item in native_manifest["episodes"]:
        name = item["episode_id"]
        payload = (collection / item["episode_dir"] / "alignment.jsonl").read_bytes()
        base.require(base.digest(payload) == item["alignment_sha256"], f"Changed alignment in {name}")
        arrays, counts = annotation(payload)
        base.require(len(arrays["sample_start"]) == item["action_count"], f"Incorrect mask length for {name}")
        file = masks / f"{name}.npz"
        if write:
            np.savez_compressed(file, **arrays)
        else:
            base.require(file.is_file() and not file.is_symlink() and file.stat().st_nlink == 1,
                         f"Invalid mask file for {name}")
            with np.load(file, allow_pickle=False) as stored:
                base.require(set(stored.files) == set(arrays) and all(stored[k].dtype == v.dtype and np.array_equal(stored[k], v)
                                                                     for k, v in arrays.items()), f"Mask mismatch for {name}")
        ledger.append(dict(episode_id=name, rows=item["action_count"], mask=f"sampling/{name}.npz",
                           mask_sha256=base.digest(file.read_bytes()), **counts))
    if not write:
        base.require(masks.resolve(strict=True) == masks and {p.name for p in masks.iterdir()} == expected_names,
                     "Unexpected sampling file inventory")
    totals = {field: sum(row[field] for row in ledger) for field in counts}
    base.require(totals["complete_windows"] - totals["quiet_windows"] - totals["cross_gap_windows"]
                 + totals["quiet_and_cross_gap_windows"] == totals["eligible_windows"], "Inconsistent mask totals")
    doc = dict(set_name=NAME, data_manifest_sha256=manifest_sha, episode_count=len(ledger),
               rows=native_manifest["total_action_count"], horizon=HORIZON, frame_stack=1,
               gap_threshold_ns=GAP_NS, gap_uses_either_camera_sequence=True,
               quiet_threshold=dict(joint_deg=JOINT_QUIET_DEG, gripper_mm=GRIP_QUIET_MM, min_seconds=QUIET_S),
               gripper_flags={"1": "negative_target_mm", "2": "sustained_terminal_target_feedback_gap"},
               terminal_gap_threshold_mm=GRIP_GAP_MM, gripper_flags_exclude_windows=False,
               totals=totals, episodes=ledger)
    raw = base.serialized(doc)
    base.put(collection / "sampling_manifest.json", raw, write)
    return doc, base.digest(raw)


def prior_snapshot(prior):
    original = (prior / "manifest.json").read_bytes()
    base.require(prior.resolve(strict=True) == prior and base.digest(original) == MANIFEST,
                 "The first I1 export does not match its verified manifest")
    manifest = json.loads(original)
    for item in manifest["episodes"]:
        ep = prior / item["episode_dir"]
        raw = (ep / "alignment.jsonl").read_bytes()
        meta = json.loads((ep / "episode_summary.json").read_bytes())
        base.require(base.digest(raw) == item["alignment_sha256"] and meta["task"] == "I1"
                     and meta["pairs"] == item["action_count"], f"First export was altered: {item['episode_id']}")
    return manifest


def check_change(prior, current):
    before = {e["episode_id"]: e for e in prior["episodes"]}
    after = {e["episode_id"]: e for e in current["episodes"]}
    base.require(len(after) == 77 and before.keys() == after.keys()
                 and current["total_action_count"] == prior["total_action_count"] - 10 == 15822,
                 "Unexpected membership or frame count in the new export")
    for name, item in after.items():
        old = before[name]
        if name == SHORTER_EPISODE:
            base.require(old["source_rows_inclusive"] == [23, 171] and item["source_rows_inclusive"] == [23, 161]
                         and item["action_count"] == old["action_count"] - 10
                         and item["stream_file_count"] == old["stream_file_count"] - 40
                         and item["source_alignment_sha256"] == old["source_alignment_sha256"]
                         and item["source_summary_sha256"] == old["source_summary_sha256"], f"Incorrect cutoff in {name}")
        else:
            base.require(item == old, f"Unexpected change in {name}")


def readback_native(collection, prior, expected_sha):
    """Compare the copy against the source fingerprints captured during construction."""
    raw = (collection / "manifest.json").read_bytes()
    manifest_sha = base.digest(raw)
    base.require(expected_sha is None or expected_sha == manifest_sha, "Unexpected data manifest digest")
    manifest = json.loads(raw)
    base.require(collection.resolve(strict=True) == collection and manifest["set_name"] == NAME
                 and {p.name for p in (collection / "episodes").iterdir()} == {e["episode_id"] for e in manifest["episodes"]},
                 "Unexpected training directory inventory")
    check_change(prior, manifest)
    for num, item in enumerate(manifest["episodes"], start=1):
        ep = collection / item["episode_dir"]
        alignment = (ep / "alignment.jsonl").read_bytes()
        lines = alignment.splitlines()
        rows = list(map(json.loads, lines))
        n = item["action_count"]
        meta = json.loads((ep / "episode_summary.json").read_bytes())
        base.require(ep.resolve(strict=True) == ep and base.digest(alignment) == item["alignment_sha256"]
                     and len(rows) == n and meta["task"] == base.TASK and meta["description"] == base.INSTRUCTION
                     and meta["outcome"] == "success" and meta["action_source"] == "direct_can_rx"
                     and meta["episode"] == "episode0" and meta["pairs"] == meta["valid_targets"] == meta["valid_feedback"] == n,
                     f"Unexpected readback metadata for {ep.name}")
        stamps = [r["sample_monotonic_ns"] for r in rows]
        base.require(all(r["target"] is not None and r["feedback"] is not None for r in rows)
                     and all(a < b for a, b in zip(stamps, stamps[1:])), f"Invalid cropped rows for {ep.name}")
        data_hash = sha256()
        bytes_read = files_read = 0
        stems = None
        for route, suffix in base.STREAMS.items():
            directory = ep / "episode0" / route
            base.require(directory.resolve(strict=True) == directory, f"Linked stream for {ep.name}")
            frames = base.stream_frames(directory, suffix, n)
            keys = [p.stem for p in frames]
            if stems is None:
                stems = keys
            base.require(keys == stems and all(abs(int(Decimal(k) * 10**9) - t) <= 500 for k, t in zip(keys, stamps)),
                         f"Bad stream timestamps for {ep.name}")
            files = frames + ([directory / "config.json"] if suffix == ".jpg" else [])
            base.require({p.name for p in directory.iterdir()} == {p.name for p in files}, f"Unexpected files in {directory}")
            for file in files:
                base.require(file.is_file() and not file.is_symlink() and file.stat().st_nlink == 1,
                             f"Missing or linked file {file}")
                contents = file.read_bytes()
                data_hash.update(f"{route}/{file.name}\t{len(contents)}\t{base.digest(contents)}\n".encode())
                bytes_read += len(contents)
                files_read += 1
        base.require(data_hash.hexdigest() == item["stream_content_sha256"] and bytes_read == item["stream_bytes"]
                     and files_read == item["stream_file_count"], f"Copied data differ from the source fingerprint for {ep.name}")
        base.native_readback(ep / "episode0", stems, lines)
        if num % 5 == 0 or num == manifest["episode_count"]:
            print(json.dumps(dict(kind="progress", stage="readback", episodes=num, total=manifest["episode_count"])), flush=True)
    return manifest, manifest_sha


def execute(tools_dir, audit_data, recheck_data, mode, expected_sha=None):
    reviewed, selected = base.approved_ranges(json.loads(audit_data), json.loads(recheck_data))
    selected[SHORTER_EPISODE] = [23, 161]
    source = (tools_dir / "recordings").resolve(strict=True)
    parent = tools_dir / "expert_sets"
    base.require(parent.resolve(strict=True) == parent, "Unexpected expert-sets directory link")
    final = parent / NAME
    prior = parent / base.SET_NAME
    old = prior_snapshot(prior)
    original = base.source_snapshot(source, reviewed)
    inputs = dict(review_sha256=base.digest(audit_data), recheck_sha256=base.digest(recheck_data),
                  previous_data_manifest_sha256=MANIFEST)
    os.umask(0o077)
    if mode == "build" and not final.exists():
        with TemporaryDirectory(prefix=".i1-v2-", dir=parent) as tmp:
            stage = Path(tmp) / NAME
            stage.mkdir()
            doc, data_sha = base.materialize(stage, source, reviewed, selected, original, inputs, write=True, set_name=NAME)
            check_change(old, doc)
            masks, mask_sha = write_sampling(stage, doc, data_sha, write=True)
            base.require(base.source_snapshot(source, reviewed) == original and prior_snapshot(prior) == old,
                         "Original source or first export changed during the build")
            stage.rename(final)
        verified = False
    else:
        doc, data_sha = readback_native(final, old, expected_sha)
        base.require(doc["inputs"] == inputs, "Unexpected build inputs")
        masks, mask_sha = write_sampling(final, doc, data_sha, write=False)
        base.require(base.source_snapshot(source, reviewed) == original and prior_snapshot(prior) == old,
                     "Original source or first export changed during readback")
        verified = True
    result = dict(kind="result", completed_at=datetime.now(base.ZONE).isoformat(timespec="seconds"),
                  path=str(final), verified=verified, episode_count=doc["episode_count"], rows=doc["total_action_count"],
                  source_metadata_checked=len(original), previous_data_manifest_sha256=MANIFEST,
                  stream_files=sum(e["stream_file_count"] for e in doc["episodes"]),
                  data_manifest_sha256=data_sha, sampling_manifest_sha256=mask_sha,
                  horizon=HORIZON, totals=masks["totals"], manifest=doc, sampling_manifest=masks)
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("tools_dir", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("recheck", type=Path)
    args = parser.parse_args()
    execute(args.tools_dir.resolve(strict=True), args.audit.read_bytes(), args.recheck.read_bytes(), args.mode)
