"""Materialize and verify the approved I1 episodes in native AgileX layout."""

import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory


TASK = "I1"
INSTRUCTION = "夹起木块，放进中间粉碟"
SET_NAME = "I1_20261206_77"
ZONE = timezone(timedelta(hours=8))
STREAMS = {"camera/color/overhead": ".jpg", "camera/color/wrist": ".jpg",
           "array/float32/follower_target": ".npy", "array/float32/follower_feedback": ".npy"}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def serialized(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def digest(raw):
    return sha256(raw).hexdigest()


def approved_ranges(baseline, recheck):
    rows = {e["episode"]: e for e in baseline["episodes"]}
    included = {name: e["training_rows_inclusive"] for name, e in rows.items()
                if e["decision"] == "candidate" and e["task"] == TASK}
    wrong = {name for name, e in rows.items() if e["decision"] == "exclude_wrong_task_label"}
    reviewed = {e["episode"]: e for e in recheck["episodes"]}
    require(len(rows) == 85 and len(included) == 75 and len(reviewed) == len(wrong) == 2 and reviewed.keys() == wrong,
            "The reviewed inventory does not match this dataset")
    for name, verdict in reviewed.items():
        e = rows[name]
        first, last = verdict["training_rows_inclusive"]
        require(verdict["decision"] == "pass" and verdict["task"] == TASK and verdict["source_task"] == e["task"] == "B1"
                and verdict["visual_result"] == "pink_dish_after_release_and_withdrawal"
                and verdict["source_alignment_sha256"] == e["alignment_sha256"]
                and verdict["independent_can_target_matches"] == e["valid_actions"]
                and verdict["independent_can_feedback_matches"] == e["valid_feedback"]
                and not verdict["can_error_frames"] and not verdict["arm_fault_status_frames"]
                and verdict["max_held_axis_step_deg"] < .7 and verdict["pair_gap_max_ms"] < 80
                and first == e["leading_null_actions"] and e["grip_release_row"] < last < e["pairs"],
                f"Failed I1 readmission criteria for {name}")
        included[name] = [first, last]
    return rows, included


def source_snapshot(root, reviewed):
    records = {}
    for name, e in reviewed.items():
        require(re.fullmatch(r"\d{8}_\d{6}_\d+", name), f"Invalid source name {name}")
        ep = root / name
        require(ep.resolve(strict=True) == ep, f"Unexpected source link {name}")
        raw_summary = (ep / "episode_summary.json").read_bytes()
        raw_rows = (ep / "alignment.jsonl").read_bytes()
        meta = json.loads(raw_summary)
        require(digest(raw_rows) == e["alignment_sha256"] and meta["task"] == e["task"]
                and meta["outcome"] == e["field_outcome"] and meta["pairs"] == e["pairs"]
                and meta["valid_targets"] == e["valid_actions"] and meta["valid_feedback"] == e["valid_feedback"],
                f"Source metadata changed since audit for {name}")
        records[name] = {"summary": digest(raw_summary), "alignment": e["alignment_sha256"]}
    return records


def put(path, raw, write):
    if write:
        with path.open("xb") as out:
            out.write(raw)
    else:
        require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1 and path.read_bytes() == raw,
                f"Copied file differs or shares an inode with another file: {path}")


def stream_frames(folder, suffix, pairs):
    frames = sorted((path for path in folder.iterdir() if re.fullmatch(r"\d+\.\d{6}", path.stem)),
                    key=lambda path: Decimal(path.stem))
    require(len(frames) == pairs and all(path.suffix == suffix and path.is_file() and not path.is_symlink()
                                         for path in frames), f"Unexpected source stream: {folder}")
    return frames


def native_readback(folder, stems, lines):
    import cv2
    import numpy as np

    for i in sorted({0, len(stems) // 2, len(stems) - 1}):
        row = json.loads(lines[i])
        for route, suffix in STREAMS.items():
            path = folder / route / (stems[i] + suffix)
            if suffix == ".jpg":
                image = cv2.imread(str(path))
                require(image is not None and image.shape == (480, 640, 3), f"Invalid training image {path}")
            else:
                value = row["target" if route.endswith("target") else "feedback"]
                array = np.load(path, allow_pickle=False)
                if array.dtype.names is not None:
                    array = array["data"]
                expected = [*value["joints_rad"], value["gripper_mm"]]
                require(array.size == 7 and np.allclose(array.ravel(), expected, rtol=1e-7, atol=1e-9),
                        f"Invalid training state or target {path}")


def materialize_episode(source, dest, checked, interval, fingerprints, write):
    name = source.name
    raw = (source / "alignment.jsonl").read_bytes()
    lines = raw.splitlines(keepends=True)
    rows = list(map(json.loads, lines))
    meta = json.loads((source / "episode_summary.json").read_bytes())
    first, last = interval
    require(digest(raw) == fingerprints["alignment"] and len(rows) == checked["pairs"]
            and meta["action_source"] == "direct_can_rx" and meta["outcome"] == "success" and meta["episode"] == "episode0"
            and first == checked["leading_null_actions"] <= checked["grip_release_row"] < last < len(rows)
            and all(r["target"] is None for r in rows[:first])
            and all(r["target"] is not None and r["feedback"] is not None for r in rows[first:]),
            f"Invalid crop or source for {name}")
    timestamps = [r["sample_monotonic_ns"] for r in rows]
    require(all(a < b for a, b in zip(timestamps, timestamps[1:])), f"Non-increasing original timestamps for {name}")
    n = last - first + 1
    stem_index = None
    data_hash = sha256()
    size = files = 0
    for route, suffix in STREAMS.items():
        folder = dest / "episode0" / route
        if write:
            folder.mkdir(parents=True)
        else:
            require(folder.resolve(strict=True) == folder, f"Unexpected directory link: {folder}")
        originals = stream_frames(source / "episode0" / route, suffix, len(rows))
        stems = [path.stem for path in originals]
        if stem_index is None:
            stem_index = stems
            require(all(abs(int(Decimal(k) * 10**9) - t) <= 500 for k, t in zip(stems, timestamps)),
                    f"Timestamp mismatch for {name}")
        else:
            require(stems == stem_index, f"Stream indices differ in {name}")
        selected = originals[first:last+1]
        if suffix == ".jpg":
            selected += [source / "episode0" / route / "config.json"]
        if not write:
            require({p.name for p in folder.iterdir()} == {p.name for p in selected}, f"Extra or missing files in {folder}")
        for original in selected:
            require(original.is_file() and not original.is_symlink(), f"Missing original file: {original}")
            contents = original.read_bytes()
            require(contents, f"Empty original file: {original}")
            put(folder / original.name, contents, write)
            data_hash.update(f"{route}/{original.name}\t{len(contents)}\t{digest(contents)}\n".encode())
            files += 1
            size += len(contents)
    kept = lines[first:last+1]
    alignment = b"".join(kept)
    put(dest / "alignment.jsonl", alignment, write)
    meta.update(task=TASK, description=INSTRUCTION, pairs=n, valid_targets=n, valid_feedback=n)
    put(dest / "episode_summary.json", serialized(meta), write)
    duration_s = (timestamps[last] - timestamps[first]) / 1e9
    rate_hz = (n - 1) / duration_s
    statistic = f"{duration_s:.4f}\ntopic:\n" + "".join(f"{route} {n} {rate_hz:.4f}\n" for route in STREAMS)
    statistic += "config:\ncamera/color/overhead 1\ncamera/color/wrist 1\n"
    put(dest / "episode0/statistic.txt", statistic.encode(), write)
    if not write:
        native_readback(dest / "episode0", stem_index[first:last+1], kept)
    return dict(episode_id=name, episode_dir=f"episodes/{name}", task=TASK, source_task=checked["task"],
                recorded_pairs=len(rows), first_action_row=0, last_action_row=n-1, action_count=n,
                source_rows_inclusive=interval, source_alignment_sha256=fingerprints["alignment"],
                source_summary_sha256=fingerprints["summary"], alignment_sha256=digest(alignment),
                stream_file_count=files, stream_bytes=size, stream_content_sha256=data_hash.hexdigest())


def materialize(collection, src, reviewed, selected, originals, inputs, write, set_name=SET_NAME):
    require(collection.resolve(strict=True) == collection, f"Unexpected collection link: {collection}")
    episodes_dir = collection / "episodes"
    if write:
        episodes_dir.mkdir()
    else:
        require(episodes_dir.resolve(strict=True) == episodes_dir
                and {p.name for p in episodes_dir.iterdir()} == set(selected), "Training episode inventory differs")
    records = []
    for index, (name, interval) in enumerate(sorted(selected.items()), start=1):
        records.append(materialize_episode(src / name, episodes_dir / name, reviewed[name], interval, originals[name], write))
        if index % 10 == 0 or index == len(selected):
            print(json.dumps({"kind": "progress", "stage": "copy" if write else "readback",
                              "episodes": index, "total": len(selected)}), flush=True)
    doc = dict(set_name=set_name, task=TASK, instruction=INSTRUCTION, format="agilex_direct_can_cropped_v1",
               indexing="zero_based_inclusive", inputs=inputs, episode_count=len(records),
               total_action_count=sum(e["action_count"] for e in records), episodes=records)
    manifest = serialized(doc)
    put(collection / "manifest.json", manifest, write)
    return doc, digest(manifest)


def execute(tools_dir, audit_data, recheck_data, mode):
    reviewed, selected = approved_ranges(json.loads(audit_data), json.loads(recheck_data))
    raw_dir = (tools_dir / "recordings").resolve(strict=True)
    parent = tools_dir / "expert_sets"
    require(parent.resolve(strict=True) == parent, "Unexpected training set directory link")
    final = parent / SET_NAME
    os.umask(0o077)
    originals = source_snapshot(raw_dir, reviewed)
    inputs = {"review_sha256": digest(audit_data), "recheck_sha256": digest(recheck_data)}
    if mode == "build" and not final.exists():
        with TemporaryDirectory(prefix=".i1-training-", dir=parent) as tmp:
            staged = Path(tmp) / SET_NAME
            staged.mkdir()
            doc, manifest_sha = materialize(staged, raw_dir, reviewed, selected, originals, inputs, write=True)
            require(source_snapshot(raw_dir, reviewed) == originals, "Source metadata changed during the copy")
            staged.rename(final)
        verified = False
    else:
        doc, manifest_sha = materialize(final, raw_dir, reviewed, selected, originals, inputs, write=False)
        require(source_snapshot(raw_dir, reviewed) == originals, "Source metadata changed during verification")
        verified = True
    result = dict(kind="result", path=str(final), completed_at=datetime.now(ZONE).isoformat(timespec="seconds"),
                  verified=verified, source_metadata_checked=len(originals), manifest_sha256=manifest_sha,
                  episode_count=doc["episode_count"], rows=doc["total_action_count"],
                  stream_files=sum(e["stream_file_count"] for e in doc["episodes"]),
                  stream_bytes=sum(e["stream_bytes"] for e in doc["episodes"]), manifest=doc)
    print(json.dumps(result, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("tools_dir", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("recheck", type=Path)
    args = parser.parse_args()
    execute(args.tools_dir.resolve(strict=True), args.audit.read_bytes(), args.recheck.read_bytes(), args.mode)
