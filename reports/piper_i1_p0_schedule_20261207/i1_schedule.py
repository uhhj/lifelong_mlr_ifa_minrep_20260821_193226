"""Latest synchronized PiPER I1 window. No motor, camera or GPU imports."""
import json
import time
from concurrent.futures import ThreadPoolExecutor

HISTORY = 8
SKEW_NS = 20_000_000
GAP_NS = 50_000_000


def stamp_of(pair):
    return max(f["host_monotonic_ns"] for f in pair)


def seq_of(pair):
    return tuple(f["sequence"] for f in pair)


def synchronized(pair):
    a, b = pair
    return abs(a["host_monotonic_ns"] - b["host_monotonic_ns"]) <= SKEW_NS


def latest_window(groups, previous):
    """Search newest end first, without assuming identical camera sequence origins.

    Only the endpoint must advance on both cameras. Intermediate pairs come
    from the camera rings even when no control query was made at their times.
    Return a short actual suffix for warmup / broken history, never pad it.
    """
    if any(not group or group[-1]["sequence"] <= old for group, old in zip(groups, previous)):
        return []
    by_seq = [{x["sequence"]: x for x in g} for g in groups]
    ends = [[x for x in g if x["sequence"] > old] for g, old in zip(groups, previous)]
    pairs = [(a, b) for a in ends[0] for b in ends[1] if synchronized((a, b))]
    pairs.sort(key=lambda pair: (stamp_of(pair), min(x["host_monotonic_ns"] for x in pair)),
               reverse=True)
    newest = []
    for pair in pairs:
        tail = [pair]
        indices = seq_of(pair)
        for back in range(1, HISTORY):
            prior = tuple(d.get(i - back) for d, i in zip(by_seq, indices))
            if any(f is None for f in prior) or not synchronized(prior):
                break
            if not 0 < stamp_of(tail[-1]) - stamp_of(prior) <= GAP_NS:
                break
            tail.append(prior)
        if len(tail) == HISTORY:
            return tail[::-1]
        if not newest:
            newest = tail[::-1]
    return newest


def _store(root, stamp, pair, rgb, rematched):
    from capture import save_pair

    # One camera stamp can belong to two distinct pairings after a phase
    # change. Never overwrite an image already referenced by an old window.
    if not rematched:
        return save_pair(root, stamp, pair, rgb)
    a, b = seq_of(pair)
    folder = root / "rematched" / f"{a}-{b}"
    folder.mkdir(parents=True, exist_ok=True)
    return {k: (folder / v).relative_to(root).as_posix()
            for k, v in save_pair(folder, stamp, pair, rgb).items()}


class WindowArchive:
    """Cache overlapping RGB pairs and save each new member of the real window."""

    def __init__(self, archive):
        self.archive = archive
        self.cache = {}
        self.last_stamp = 0
        self.history_writer = ThreadPoolExecutor(max_workers=2)

    def close(self):
        self.history_writer.shutdown(wait=True)

    def predict(self, model, window, query):
        import numpy as np

        stamps = [stamp_of(pair) for pair in window]
        sequences = [seq_of(pair) for pair in window]
        pixels, records, pending = [], [], []
        current = {}
        for pair, stamp, seq in zip(window, stamps, sequences):
            key = stamp, seq
            if key in self.cache:
                rgb, record = self.cache[key]
            else:
                rgb = model.prepare_views([f["image"] for f in pair])
                cameras = {name: {k: f[k] for k in ("sequence", "host_monotonic_ns",
                                                    "read_started_monotonic_ns")}
                           for name, f in zip(("external", "wrist"), pair)}
                record = dict(stamp=stamp, cameras=cameras)
                pool = self.archive.writer if stamp == stamps[-1] else self.history_writer
                pending.append((record, pool.submit(_store, self.archive.root, stamp, pair,
                                                    rgb, stamp <= self.last_stamp)))
            current[key] = rgb, record
            pixels.append(rgb)
            records.append(record)
        pred = model.predict_window(np.stack(pixels), query, stamps, sequences)
        predicted_ns = time.monotonic_ns()
        for record, future in pending:
            record["images"] = future.result()
        self.cache = current
        self.last_stamp = stamps[-1]
        a, b = window[-1]
        row = dict(**records[-1], history=stamps, window=records,
                   skew_ns=abs(a["host_monotonic_ns"] - b["host_monotonic_ns"]),
                   feedback_ns=query["feedback_ns"], q=query["q"], p=pred,
                   mode_at_query=query["mode_at_query"], predicted_ns=predicted_ns,
                   plan=model.trace)
        self.archive.index.write(json.dumps(row, allow_nan=False) + "\n")
        return pred, records[-1]["images"]
