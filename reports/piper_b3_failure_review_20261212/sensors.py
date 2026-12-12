"""Compare the passive CAN archive with dispatch feedback and check the two camera clocks and start landmarks."""

import json
import struct

import cv2
import numpy as np
from field import cache, load, pct, project, read_run, ref_i, rows, state, train, vals

folder = project / "diagnostics/piper_passive_autoreconnect"
fmt = struct.Struct(load(folder / "ready.json")["record_layout"])


def passive(ts):
    p, e, s, a = read_run(ts)
    start = s["mono_ns"]
    end = e[-1]["mono_ns"]
    feedback = []
    tx = []
    for path in sorted(folder.glob("frames-????????.bin")):
        n = path.stat().st_size // fmt.size
        if not n:
            continue
        with path.open("rb") as f:
            first = fmt.unpack(f.read(fmt.size))[1]
            f.seek((n - 1) * fmt.size)
            last = fmt.unpack(f.read(fmt.size))[1]
            if first > end + 500000000 or last < start - 500000000:
                continue
            f.seek(0)
            for _, time, code, flags, length, _, data in fmt.iter_unpack(f.read(n * fmt.size)):
                if (
                    start - 500000000 <= time <= end + 500000000
                    and code in (0x159, 0x2A8)
                    and length == 8
                ):
                    val, eff, status, mode = struct.unpack(">ihBB", data)
                    (feedback if code == 0x2A8 else tx).append(
                        (time, val / 1000, eff / 1000, status, mode)
                    )
    b = {"count": len(feedback), "tx": len(tx)}
    if feedback:
        fb = np.asarray(feedback)
        q = np.asarray([r["measured_at_send"][6] for r in a])
        stamps = np.asarray([r["measured_at_send_ns"]["gripper_ns"] for r in a])
        kk = np.abs(fb[:, 0, None] - stamps).argmin(axis=0)
        f = fb[kk]
        idx = np.abs(f[:, 0] - stamps) < 1e7
        b.update(
            matched=int(idx.sum()),
            native_min=vals(f[:, 1].min()),
            diff_pct=pct((q - f[:, 1])[idx]),
            native_range=vals([min(f[:, 1]), max(f[:, 1])]),
            mode=vals(np.unique(f[:, 4])),
            sample=vals(np.c_[np.arange(len(q)), q, f[:, 1], f[:, 2]][[0, 47, 48, 49, 88, -1]]),
            torque_end=pct(abs(fb[(fb[:, 0] > end - 200000000) & (fb[:, 0] <= end), 2])),
        )
    return b


def camera(ts):
    p, e, s, a = read_run(ts)
    t0 = s["mono_ns"]
    stop = e[-1]["mono_ns"]
    d = p.with_suffix("")
    inputrows = [r for r in rows(d / "inputs.jsonl") if r.get("mode_at_query") == "execute"]
    b = dict(
        last_history_lengths=[len(y["history"]) for y in inputrows[-3:]],
        last_history_ready=inputrows[-1]["plan"].get("ready"),
        last_pair_gap_ms=vals((inputrows[-1]["stamp"] - inputrows[-2]["stamp"]) / 1e6),
        max_skew_ms=vals(max(r["skew_ns"] for r in inputrows) / 1e6),
        cameras={},
    )
    for cam in ["wrist", "external"]:
        v = [
            r
            for r in rows(d / ("camera_timing_" + cam + ".jsonl"))
            if r["kind"] == "frame" and t0 <= r["host_monotonic_ns"] <= stop
        ]
        gaps = []
        for l, r in zip(v, v[1:]):
            dt = (r["host_monotonic_ns"] - l["host_monotonic_ns"]) / 1e6
            if dt > 50 or r["device_frame_counter"] - l["device_frame_counter"] != 1:
                gaps.append(
                    dict(
                        time=vals((r["host_monotonic_ns"] - t0) / 1e9),
                        host_ms=vals(dt),
                        pts_ms=vals((r["device_pts_us"] - l["device_pts_us"]) / 1e3),
                        device=[l["device_frame_counter"], r["device_frame_counter"]],
                        v4l2=[l["v4l2_sequence"], r["v4l2_sequence"]],
                    )
                )
        b["cameras"][cam] = dict(n=len(v), gaps=gaps)
    return b


def geometry(ts):
    p, e, s, a = read_run(ts)
    demos = np.load(cache / "images.npy", mmap_mode="r")[train[ref_i]["start"]].transpose(0, 2, 3, 1)
    views = np.split(
        cv2.cvtColor(cv2.imread(str(p.with_suffix("") / a[0]["images"]["model"])), cv2.COLOR_BGR2RGB),
        2,
        axis=1,
    )

    def match(cam, x, y, n):
        patch = demos[cam][y - n : y + n + 1, x - n : x + n + 1]
        l, u = max(0, x - n - 25), max(0, y - n - 25)
        area = views[cam][u : y + n + 26, l : x + n + 26]
        _, score, _, pos = cv2.minMaxLoc(cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED))
        return [l + pos[0] + n - x, u + pos[1] + n - y, round(score, 3)]

    return dict(
        max_joint_delta_deg=vals(
            np.max(np.abs(np.degrees(state[train[ref_i]["start"], :6] - s["initial"][:6])))
        ),
        landmarks={
            k: [match(v, x, y, n) for n in (6, 8, 10)]
            for k, v, x, y in [
                ("wrist_handle", 1, 72, 84),
                ("wrist_block", 1, 85, 54),
                ("external_handle", 0, 88, 31),
                ("external_block", 0, 114, 33),
            ]
        },
    )


print(
    json.dumps(
        {
            ts: dict(bus=passive(ts), camera=camera(ts), geometry=geometry(ts))
            for ts in ["213027", "214114"]
        }
    )
)
