"""Bind I1 v2 to a chronological split and a shared eight-history/eight-action cache."""

import argparse
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cv2
import numpy as np


DATA_SHA = "f317e2461ca3edab1d7d0fc5d408a8ea7a4ea53e02c4da390dad62a1892aa83a"
MASK_SHA = "351b9c2e8d934c98cfbf42e8bd35cd789279e42a59b2eeabaa00d4a97563b5f5"
FRAMES = 15822
HISTORY = HORIZON = 8
HEIGHT, WIDTH = 144, 192
CAMERAS = ("overhead", "wrist")
SPLIT_COUNTS = {"train": 61, "val": 8, "test": 8}


@dataclass
class Episode:
    name: str
    split: str
    start: int
    state: np.ndarray
    command: np.ndarray
    stamps: np.ndarray
    grip_valid: np.ndarray
    gap_after: np.ndarray
    indices: np.ndarray
    camera_files: tuple


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_bytes(path, expected_digest):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected_digest, f"Unexpected fingerprint for {path.name}")
    return raw


def stream_files(root, route, suffix, n):
    directory = root / route
    require(directory.resolve(strict=True) == directory, f"Linked stream {directory}")
    with os.scandir(directory) as contents:
        entries = {item.name: item.is_file(follow_symlinks=False) for item in contents}
    if suffix == ".jpg":
        require(entries.pop("config.json", False), f"Missing camera configuration in {directory}")
    require(len(entries) == n and all(is_file and re.fullmatch(r"\d+\.\d{6}" + re.escape(suffix), name)
                                     for name, is_file in entries.items()), f"Unexpected files in {directory}")
    return sorted((directory / name for name in entries), key=lambda p: Decimal(p.stem))


def strict_starts(sample_start, gap_after):
    """A start covers eight measured observations, the preceding goal, and eight targets."""
    n = len(sample_start)
    prefix = np.r_[0, np.cumsum(gap_after, dtype=np.int64)]
    starts = np.flatnonzero(sample_start)
    starts = starts[(starts >= HISTORY - 1) & (starts + HORIZON <= n)]
    return starts[prefix[starts + HORIZON - 1] == prefix[starts - HISTORY + 1]]


def read_episode(dataset, native, ledger, split, start):
    name = native["episode_id"]
    directory = dataset / "episodes" / name
    n = native["action_count"]
    require(native["task"] == "I1" and native["episode_dir"] == f"episodes/{name}" and
            directory.resolve(strict=True) == directory and ledger["rows"] == n,
            f"Unexpected episode contract for {name}")
    meta = json.loads((directory / "episode_summary.json").read_bytes())
    require(meta["task"] == "I1" and meta["outcome"] == "success" and meta["action_source"] == "direct_can_rx" and
            meta["episode"] == "episode0" and meta["pairs"] == meta["valid_feedback"] == meta["valid_targets"] == n,
            f"Unexpected episode summary for {name}")
    sidecar = checked_bytes(directory / "alignment.jsonl", native["alignment_sha256"])
    rows = [json.loads(line) for line in sidecar.splitlines()]
    require(len(rows) == n, f"Wrong alignment row count for {name}")
    stamps = np.array([row["sample_monotonic_ns"] for row in rows], dtype=np.int64)
    dt = np.diff(stamps)
    jumps = np.array([np.diff([row["cameras"][role]["sequence"] for row in rows]) for role in CAMERAS])
    require(np.all(dt > 0) and np.all(jumps > 0), f"Time or camera sequence reversed in {name}")
    gaps = (dt > 50_000_000) | np.any(jumps > 1, axis=0)
    state, command = [np.array([[*row[key]["joints_rad"], row[key]["gripper_mm"]] for row in rows], dtype=np.float32)
                      for key in ("feedback", "target")]
    require(all(x.shape == (n, 7) and np.isfinite(x).all() for x in (state, command)),
            f"Invalid arm or gripper values in {name}")
    require(ledger["mask"] == f"sampling/{name}.npz", f"Unexpected mask path for {name}")
    mask_path = dataset / "sampling" / f"{name}.npz"
    with np.load(io.BytesIO(checked_bytes(mask_path, ledger["mask_sha256"])), allow_pickle=False) as masks:
        is_quiet = masks["quiet_start"]
        sample = masks["sample_start"]
        grip_flags = masks["gripper_flags"]
        require(is_quiet.shape == sample.shape == grip_flags.shape == (n,) and
                is_quiet.dtype == sample.dtype == np.bool_ and grip_flags.dtype == np.uint8,
                f"Unexpected mask shape or dtype for {name}")
        require(masks["gap_after"].dtype == np.bool_ and np.array_equal(masks["gap_after"], gaps),
                f"Time and camera gaps differ from the frozen mask in {name}")
        complete = np.arange(n) + HORIZON <= n
        gap_windows = np.zeros(n, dtype=bool)
        gap_prefix = np.r_[0, np.cumsum(gaps, dtype=np.int64)]
        positions = np.flatnonzero(complete)
        gap_windows[positions] = gap_prefix[positions + HORIZON - 1] != gap_prefix[positions]
        require(np.array_equal(complete, masks["full_window"]) and
                np.array_equal(gap_windows, masks["cross_gap_window"]) and
                np.array_equal(sample, complete & ~gap_windows & ~is_quiet) and
                sample.sum() == ledger["eligible_windows"], f"Forward window index mismatch in {name}")
        require(np.all(grip_flags <= 3) and np.array_equal((grip_flags & 1) != 0, command[:, 6] < 0) and
                int(((grip_flags & 2) != 0).sum()) == ledger["terminal_grip_gap_rows"],
                f"Gripper flags differ from the cropped rows in {name}")

    folder = directory / "episode0"
    camera_files = tuple(stream_files(folder, f"camera/color/{role}", ".jpg", n) for role in CAMERAS)
    vectors = tuple(stream_files(folder, f"array/float32/follower_{kind}", ".npy", n)
                    for kind in ("target", "feedback"))
    stems = [file.stem for file in camera_files[0]]
    require(all([file.stem for file in files] == stems for files in (*camera_files, *vectors)) and
            all(abs(int(Decimal(k) * 10**9) - int(t)) <= 500 for k, t in zip(stems, stamps)),
            f"The four streams do not share the alignment time index in {name}")
    return Episode(name, split, start, state, command, stamps, grip_flags == 0, np.r_[gaps, True],
                   strict_starts(sample, gaps) + start, camera_files)


def stats(values, jaw_valid=None):
    lo, hi = np.percentile(values.astype(np.float64), [1, 99], axis=0)
    if jaw_valid is not None:
        lo[6], hi[6] = np.percentile(values[jaw_valid, 6].astype(np.float64), [1, 99])
    return (0.5 * (lo + hi)).tolist(), np.maximum(0.5 * (hi - lo), [0.01] * 6 + [1.0]).tolist()


def scan(dataset):
    native = json.loads(checked_bytes(dataset / "manifest.json", DATA_SHA))
    masks = json.loads(checked_bytes(dataset / "sampling_manifest.json", MASK_SHA))
    require(native["set_name"] == masks["set_name"] == "I1_20261206_77_v2" and
            native["task"] == "I1" and masks["data_manifest_sha256"] == DATA_SHA and
            native["total_action_count"] == masks["rows"] == FRAMES and masks["horizon"] == HORIZON and
            masks["gap_threshold_ns"] == 50_000_000 and masks["gap_uses_either_camera_sequence"],
            "Unexpected frozen dataset and mask contract")
    listings = sorted(native["episodes"], key=lambda item: item["episode_id"])
    episodes = [item["episode_id"] for item in listings]
    by_name = {item["episode_id"]: item for item in masks["episodes"]}
    require(len(episodes) == len(set(episodes)) == len(by_name) == sum(SPLIT_COUNTS.values()) == 77 and
            set(episodes) == by_name.keys() == {p.name for p in (dataset / "episodes").iterdir()} and
            all(re.fullmatch(r"\d{8}_\d{6}_\d+", name) for name in episodes), "Wrong episode inventory")
    split_names = [name for name, size in SPLIT_COUNTS.items() for _ in range(size)]
    records = []
    start = 0
    for item, split in zip(listings, split_names):
        record = read_episode(dataset, item, by_name[item["episode_id"]], split, start)
        records.append(record)
        start += len(record.stamps)
    require(start == FRAMES, "Unexpected number of cropped frames")
    return records


def cache_arrays(records):
    arrays = {
        "state": np.concatenate([e.state for e in records]),
        "command": np.concatenate([e.command for e in records]),
        "stamps_ns": np.concatenate([e.stamps for e in records]),
        "gripper_valid": np.concatenate([e.grip_valid for e in records]),
        "gap_after": np.concatenate([e.gap_after for e in records]),
    }
    for split in SPLIT_COUNTS:
        arrays[split] = np.concatenate([e.indices for e in records if e.split == split]).astype(np.int64)
        require(arrays[split].size and np.all(np.diff(arrays[split]) > 0), f"Empty or unordered {split} indices")
    train_stop = records[SPLIT_COUNTS["train"]].start
    q_center, q_scale = stats(arrays["state"][:train_stop])
    a_center, a_scale = stats(arrays["command"][:train_stop], arrays["gripper_valid"][:train_stop])
    meta = dict(dataset_manifest_sha256=DATA_SHA, sampling_manifest_sha256=MASK_SHA, frames=FRAMES,
                history=HISTORY, horizon=HORIZON, state_center=q_center, state_scale=q_scale,
                command_center=a_center, command_scale=a_scale, image_shape=[FRAMES, 2, 3, HEIGHT, WIDTH],
                contrast_splits="chronological_episode_counts_61_8_8",
                gripper_invalid_rows=int((~arrays["gripper_valid"]).sum()),
                gap_after_true_rows=int(arrays["gap_after"].sum()),
                gap_after_semantics="gap_before_next_row_or_final_row_of_episode",
                episodes=[dict(episode_id=e.name, start=e.start, stop=e.start + len(e.stamps), split=e.split,
                               windows=len(e.indices)) for e in records],
                splits={s: dict(episodes=SPLIT_COUNTS[s], frames=sum(len(e.stamps) for e in records if e.split == s),
                                windows=len(arrays[s])) for s in SPLIT_COUNTS},
                index_sha256={s: sha256(arrays[s].astype("<i8", copy=False).tobytes()).hexdigest() for s in SPLIT_COUNTS},
                normalization=dict(method="train_p01_p99_midpoint_half_span", joint_scale_floor_rad=0.01,
                                   gripper_scale_floor_mm=1.0, gripper_command_excludes_flagged_rows=True),
                camera_order=list(CAMERAS))
    return arrays, meta


def rgb(file):
    bgr = cv2.imdecode(np.frombuffer(file.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    require(bgr is not None and bgr.shape == (480, 640, 3), f"Invalid camera frame {file.name}")
    small = cv2.resize(bgr, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)


def write_cache(cache, records, arrays, meta):
    # The private temporary directory is a sibling of the final cache, so the rename is atomic.
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".i1-ode-cache-", dir=cache.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir(mode=0o700)
        for name, a in arrays.items():
            np.save(stage / f"{name}.npy", a, allow_pickle=False)
        images = np.lib.format.open_memmap(stage / "images.npy", mode="w+", dtype=np.uint8,
                                          shape=tuple(meta["image_shape"]))
        for count, episode in enumerate(records, 1):
            for view, files in enumerate(episode.camera_files):
                for offset, file in enumerate(files):
                    images[episode.start + offset, view] = rgb(file)
            if count % 5 == 0 or count == len(records):
                print(json.dumps(dict(kind="progress", stage="decode", episodes=count, total=len(records))), flush=True)
        images.flush()
        del images
        (stage / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
        check_cache(stage, records, arrays, meta)
        stage.rename(cache)


def check_cache(cache, records, arrays, meta):
    require(json.loads((cache / "metadata.json").read_bytes()) == meta, "The cache contract differs from the frozen index")
    for name, expected in arrays.items():
        actual = np.load(cache / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        require(actual.dtype == expected.dtype and np.array_equal(actual, expected), f"Cache values differ in {name}.npy")
    images = np.load(cache / "images.npy", mmap_mode="r", allow_pickle=False)
    require(images.shape == tuple(meta["image_shape"]) and images.dtype == np.uint8, "Unexpected image cache array")
    for count, episode in enumerate(records, 1):
        for view, files in enumerate(episode.camera_files):
            for i in (0, len(files) // 2, len(files) - 1):
                require(np.array_equal(images[episode.start + i, view], rgb(files[i])),
                        f"Cache camera view or timestamp mismatch in {episode.name} at row {i}")
        if count % 10 == 0 or count == len(records):
            print(json.dumps(dict(kind="progress", stage="readback", episodes=count, total=len(records))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("cache_dir", type=Path)
    args = parser.parse_args()
    dataset = args.dataset_dir.resolve(strict=True)
    cache = args.cache_dir.resolve()
    require(dataset != cache and dataset not in cache.parents and cache not in dataset.parents,
            "The cache must be separate from the frozen dataset directory")
    cv2.setNumThreads(1)
    records = scan(dataset)
    arrays, meta = cache_arrays(records)
    if args.mode == "build" and not cache.exists():
        write_cache(cache, records, arrays, meta)
    else:
        check_cache(cache, records, arrays, meta)
    result = {k: meta[k] for k in ("dataset_manifest_sha256", "sampling_manifest_sha256", "frames", "history", "horizon",
                                  "splits", "index_sha256", "gripper_invalid_rows", "gap_after_true_rows", "image_shape")}
    print(json.dumps(dict(kind="result", verified=True, **result), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
