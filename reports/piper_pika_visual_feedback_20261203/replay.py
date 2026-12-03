"""Read archived wrist frames and motor reports for the four visually reviewed clips."""
import argparse
import base64
import bisect
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper_b1_pika_root_cause_audit_20261202"))
from audit import packets
from replacement_audit import FRAME, sdk_width

TZ = timezone(timedelta(hours=8))
CASES = {
    "20261127_213755": ("stop", range(961, 978)),
    "20261202_223609": ("pcap", range(3593, 3619)),
    "20261201_200325": ("trace", [136, 206, 276, 347]),
    "20261201_215832": ("trace", [563, 592, 621, 651]),
}


def inner_faces(wrist):
    # Native wrist rows 382–388. The search ranges apply to these reviewed,
    # visibly open clips only. They cannot test for fingertip contact.
    profile = np.median(wrist[382:389].astype(float), axis=0)
    integral = np.vstack([np.zeros((1, 3)), np.cumsum(profile, axis=0)])
    def contrast(x, direction):
        left = (integral[x-2] - integral[x-8]) / 6
        right = (integral[x+8] - integral[x+2]) / 6
        inside, outside = (left, right) if direction == 1 else (right, left)
        if max(inside) > 70 or np.mean(outside-inside) < 4:
            return -1
        gradient = direction * (profile[x+1] - profile[x-2])
        return (.35*np.linalg.norm(np.maximum(outside-inside, 0))
                + .65*np.linalg.norm(np.maximum(gradient, 0)))
    right_scores = {x: contrast(x, -1) for x in range(365, 530)}
    best = None
    for left in range(185, 332):
        left_score = contrast(left, 1)
        if left_score < 8:
            continue
        for right in range(max(365, 694-left), min(529, 716-left)+1):
            right_score = right_scores[right]
            if right_score >= 8:
                score = (min(left_score, right_score) + .08*(min(120, left_score)+min(120, right_score))
                         - .16*abs(right+left-706))
                if best is None or score > best[0]:
                    best = (score, left, right)
    if best is None:
        raise ValueError("Inner faces not resolved in a reviewed frame")
    return best[1:]


def usb_samples(pair):
    wall, mono = map(int, (pair/"timeline.txt").read_text().split()[:2])
    tail = b""
    for stamp, data in packets(pair/"pika.pcap"):
        if data[8:11] != b"C\x03\x82" or len(data) <= 64:
            continue
        tail += data[64:]
        end = 0
        for item in FRAME.finditer(tail):
            end = item.end()
            try:
                data_object = json.loads(item.group())
                angle = float(data_object["motor"]["Position"])
                _ = float(data_object["motor"]["Speed"]), int(data_object["motorstatus"]["Status"], 16)
            except (ValueError, KeyError, TypeError):
                continue
            if np.isfinite(angle):
                yield stamp-wall+mono, angle
        tail = tail[end:][-512:]


def journal_samples(folder, source):
    file = folder/"pika.jsonl" if source == "trace" else folder.with_suffix(".jsonl")
    with file.open("rb") as f:
        for row in map(json.loads, f):
            if source == "stop" and row["event"] != "pika_stop_trace":
                continue
            for frame in row.get("frames", []):
                raw = frame.get("usb_frame") or base64.b64decode(frame["raw_b64"])
                yield frame["rx_ns"], json.loads(raw)["motor"]["Position"]


def replay(root):
    work = root/"agilex_data_tools"/"policy_runs"
    output = []
    for prefix, (source, selection) in CASES.items():
        folder, = [p for p in work.glob(prefix+"_*") if p.is_dir()]
        if source == "pcap":
            pair, = (root/"diagnostics"/"pika_usb_evidence").glob("pair_20261202_223729_*")
            samples = sorted(set(usb_samples(pair)))
        else:
            samples = sorted(set(journal_samples(folder, source)))
        stamps = [t for t, q in samples]
        with folder.with_suffix(".jsonl").open("rb") as f:
            head = json.loads(f.readline())
        with (folder/"inputs.jsonl").open("rb") as f:
            for i, row in enumerate(map(json.loads, f)):
                if i not in selection:
                    continue
                scene = cv2.imdecode(np.fromfile(folder/row["images"]["scene"], dtype=np.uint8), cv2.IMREAD_COLOR)
                assert scene.shape == (480, 1280, 3)
                left, right = inner_faces(scene[:, 640:])
                t = row["cameras"]["wrist"]["host_monotonic_ns"]
                j = bisect.bisect_left(stamps, t)
                idx = min((k for k in (j-1,j) if 0 <= k < len(samples)), key=lambda k: abs(stamps[k]-t))
                rx, q = samples[idx]
                assert abs(rx-t) <= 12_000_000
                clock = datetime.fromtimestamp((t+head["wall_ns"]-head["mono_ns"])/1e9, TZ)
                output.append(dict(session=prefix, frame=i, beijing=clock.isoformat(timespec="milliseconds"),
                                   left_px=left, right_px=right, gap_px=right-left, motor_rad=q,
                                   sdk_mm=round(sdk_width(q),3), rx_minus_wrist_ms=round((rx-t)/1e6,3), source=source))
    assert len(output) == sum(len(ids) for _, ids in CASES.values())
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    rows = replay(args.archive_root)
    with args.output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
