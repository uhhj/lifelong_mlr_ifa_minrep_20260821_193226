"""Same inputs for all three I1 EMA50s. No live control or camera access."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

station, helpers = map(Path, sys.argv[1:3])
sys.path[:0] = [str(helpers), str(station)]
from replay import baseline, digest, isolate, open_case, simulate

isolate()
sys.path.remove(str(helpers))
from i1_policy import I1Predictor
from i1_schedule import latest_window

torch.set_num_threads(4)
cv2.setNumThreads(1)
profiles = json.loads((station / "profiles.json").read_bytes())
logs = station.parent / "policy_runs"
cache = station.parent.parent / "offline_diagnostics/i1_ode_state_20261207/cache"


def case(key):
    (path,) = logs.glob("20261207_" + key + "_*I1*.jsonl")
    return open_case(path)


header, start, sent, pairs, pixels, receipt = case("184028")
_, _, _, other, other_px, other_receipt = case("161104")
assert (
    receipt["execution_log_sha256"] == "ec76a718f018116ec9a154939fd1b98d671165ee52280b92a8015a326d56c540"
)
assert (
    other_receipt["execution_log_sha256"]
    == "4936899656b6fde3b8f91bc676e9d54eedeb7f6d5ad184d2d9ca1f80388d7de0"
)
assert len(sent) == 87 and header["policy"]["group"] == "zero"
rows = pairs[7:]
sends = [x["send_started_ns"] for x in sent]
stamps = [x["stamp"] for x in rows]
times = np.array([(s - start) / 1e9 for s in stamps])
step = np.array([row["plan"]["offset"] for row in rows])
assert all(row["plan"]["chunk_stamp"] == stamps[i - step[i]] for i, row in enumerate(rows))


def load(key):
    return np.load(cache / (key + ".npy"), mmap_mode="r", allow_pickle=False)


ims, state, command, gaps = [load(x) for x in ("images", "state", "command", "gap_after")]
metadata = json.loads((cache / "metadata.json").read_bytes())
assert digest(cache / "metadata.json") == header["policy"]["metadata_sha256"]
train = [e for e in metadata["episodes"] if e["split"] == "train"]


def close_index(e):
    lo, hi = e["start"], e["stop"]
    return next(i for i in range(lo + 7, hi - 2) if (command[i : i + 3, 6] < 50).all())


def field(i, source=pairs, images=pixels):
    row = source[i + 7]
    return (
        images[i : i + 8],
        np.asarray(row["q"], np.float32),
        np.asarray(row["plan"]["previous_sent"], np.float32),
    )


def demo(i):
    assert not gaps[i - 7 : i].any()
    return ims[i - 7 : i + 1].transpose(0, 1, 3, 4, 2), state[i], command[i - 1]


def run(model, frames, q, anchor):
    a = np.ascontiguousarray(frames.transpose(0, 1, 4, 2, 3)[None])
    return model._rollout(a, q, anchor)


def num(x):
    return round(float(x), 3)


def score(v):
    v = np.asarray(v)
    i = int(v.argmin())
    return dict(min_mm=num(v[i]), at_index=i, at_frame_s=num(times[i]), under_50=int((v < 50).sum()))


def swap(model, i, ref):
    x, q, a = field(i)
    y, t, _ = ref
    w = x.copy()
    w[:, 1] = y[:, 1]
    h = x.copy()
    h[:, 0] = y[:, 0]
    options = dict(
        actual=(x, q),
        wrist=(w, q),
        overhead=(h, q),
        both=(y, q),
        feedback=(x, t),
        full_reference=(y, t),
        arm_only=(x, np.r_[t[:6], q[6]]),
        jaw_only=(x, np.r_[q[:6], t[6]]),
    )

    def predict(inputs):
        z = run(model, *inputs, a)[:, 6]
        return [num(z[0]), num(z.min())]

    return {k: predict(v) for k, v in options.items()}


def geometry(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (7, 36, 42), (32, 244, 235))
    mask[:50, :] = 0
    mask[:, :20] = 0
    mask[:, 172:] = 0
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    ident = 1 + stats[1:, 4].argmax()
    x, y, w, h, area = stats[ident]
    return dict(
        visible_wood_center_px=[num(z) for z in centers[ident]],
        bbox_px=list(map(int, (x, y, w, h))),
    )


def describe(i):
    rgb = pixels[i + 7, 1]
    z = geometry(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    left = np.flatnonzero(gray[115, :100] < 38)[-1]
    right = 110 + np.flatnonzero(gray[115, 110:] < 38)[0]
    return dict(
        **z,
        frame_s=num(times[i]),
        j2_deg=num(np.degrees(rows[i]["q"][1])),
        finger_edges_px=[int(left), int(right)],
    )


refrow = close_index(train[51])
refs = {"field_1613_122": field(122, other, other_px), "preset_demo_close": demo(refrow)}
out = dict(
    receipt=receipt,
    positive_reference=other_receipt,
    checkpoint_metadata=digest(cache / "metadata.json"),
    dependency_sha256={f: digest(station / f) for f in ("i1_policy.py", "i1_schedule.py")},
    replay_sha256=digest(helpers / "replay.py"),
    image_time_end_s=num(times[-1]),
    last_send_s=num((sends[-1] - start) / 1e9),
    frames={i: describe(i) for i in [40, 50, 55, 60, 65, 70, 80, 86]},
    demo_ref=dict(
        **geometry(ims[refrow, 1].transpose(1, 2, 0)),
        index=refrow - train[51]["start"],
        j2_deg=num(np.degrees(state[refrow, 1])),
        width_mm=num(state[refrow, 6]),
    ),
    groups={},
)
for group in ("zero", "clean", "noise"):
    profile = profiles["I1-ode50-" + group + "-20261207"]
    model = I1Predictor(profile, device="cuda")
    if group == "zero":
        legacy, costs, first_cost = baseline(model, pairs, pixels, sends, start)
        assert legacy["max_ema_joint_rad_error"] == legacy["max_ema_width_mm_error"] == 0
        out["zero_reproduction"] = legacy
    forecast = np.stack([run(model, *field(i)) for i in range(len(rows))])
    original = forecast[np.arange(len(step)) - step, step]
    if group == "zero":
        np.testing.assert_array_equal(original, np.asarray([x["p"] for x in rows]))
    indexes = []

    class Inspect:
        def reset_history(self):
            model.reset_history()

        def predict_window(self, images, query, ts, seq):
            ans = model.predict_window(images, query, ts, seq)
            self.trace = model.trace
            j = stamps.index(ts[-1])
            k = self.trace["offset"]
            np.testing.assert_array_equal(ans, forecast[j - k, k])
            indexes.append((j, k, ans[6]))
            return ans

    p0 = simulate(Inspect(), latest_window, pairs, pixels, start, costs, first_cost)
    for k in ("measured_predict_window_new_ms", "measured_predict_window_reuse_ms"):
        del p0[k]
    i, j = map(int, np.unravel_index(np.argmin(forecast[:, :, 6]), forecast[:, :, 6].shape))
    by_phase = {}
    for a, b in [(0, 39), (40, 54), (55, 69), (70, 86)]:
        z = forecast[a : b + 1, :, 6]
        by_phase[f"{a}-{b}"] = dict(
            first_min=num(z[:, 0].min()),
            any_min=num(z.min()),
            selected_min=num(min(v for k, _, v in indexes if a <= k <= b)),
        )
    # All test episodes, picked solely by the expert's command crossing.
    # Compare the same jaw head once before and once at that event.
    independent = []
    for e in (e for e in metadata["episodes"] if e["split"] == "test"):
        at = close_index(e)
        rec = {}
        for back in [6, 0]:
            k = at - back
            if k < e["start"] + 7 or gaps[k - 7 : k].any():
                rec[str(back)] = None
                continue
            ref = demo(k)
            x, q, anchor = field(86)
            y, t, _ = ref
            wrist = x.copy()
            wrist[:, 1] = y[:, 1]
            overhead = x.copy()
            overhead[:, 0] = y[:, 0]

            def measure(fr, obs, anc):
                widths = run(model, fr, obs, anc)[:, 6]
                return [num(widths[0]), num(widths.min())]

            rec[str(back)] = dict(
                feedback_mm=num(t[6]),
                wrist=measure(wrist, q, anchor),
                overhead=measure(overhead, q, anchor),
                feedback=measure(x, t, anchor),
                reference=measure(y, t, anchor),
            )
        independent.append(rec)
    out["groups"][group] = dict(
        heldout=independent,
        sha256=profile["sha256"],
        as_recorded=score(original[:, 6]),
        p0=p0,
        p0_under_50=sum(v < 50 for _, _, v in indexes),
        p0_ends=[k for k, _, _ in indexes],
        fresh_first=score(forecast[:, 0, 6]),
        all_slots=dict(
            min_mm=num(forecast[i, j, 6]),
            index=i,
            slot=j,
            windows_under_50=int((forecast[:, :, 6].min(axis=1) < 50).sum()),
        ),
        phases=by_phase,
        diagnostic_mm={
            k: [num(forecast[k, 0, 6]), num(forecast[k, :, 6].min())]
            for k in [40, 50, 55, 60, 65, 70, 80, 86]
        },
        swaps={key: {k: swap(model, k, ref) for k in [50, 60, 70, 86]} for key, ref in refs.items()},
    )
    model = None
assert all(r["p0_ends"] == out["groups"]["zero"]["p0_ends"] for r in out["groups"].values())
print(json.dumps(out, allow_nan=False))
