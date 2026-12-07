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

assert (
    receipt["execution_log_sha256"] == "ec76a718f018116ec9a154939fd1b98d671165ee52280b92a8015a326d56c540"
)

assert len(sent) == 87 and header["policy"]["group"] == "zero"
rows = pairs[7:]
sends = [x["send_started_ns"] for x in sent]
stamps = [x["stamp"] for x in rows]
times = np.array([(s - start) / 1e9 for s in stamps])
step = np.array([row["plan"]["offset"] for row in rows])
assert all(row["plan"]["chunk_stamp"] == stamps[i - step[i]] for i, row in enumerate(rows))


def field(i, source=pairs, images=pixels):
    row = source[i + 7]
    return (
        images[i : i + 8],
        np.asarray(row["q"], np.float32),
        np.asarray(row["plan"]["previous_sent"], np.float32),
    )


def run(model, frames, q, anchor):
    a = np.ascontiguousarray(frames.transpose(0, 1, 4, 2, 3)[None])
    return model._rollout(a, q, anchor)


def num(x):
    return round(float(x), 3)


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


camera = json.loads((station / "wrist_camera.json").read_bytes())
out = dict(
    receipt=receipt,
    camera=camera,
    camera_hash=digest(station / "wrist_camera.json"),
    helpers_sha=digest(helpers / "replay.py"),
    start=start,
    sends=sends,
    finished=[x["send_finished_ns"] for x in sent],
    stamps=stamps,
    step=step.tolist(),
    previous=[r["plan"]["previous_sent"] for r in rows],
    q=[x["q"] for x in rows],
    sent=[r["sent"] for r in sent],
    measured=[r["measured_at_send"] for r in sent],
    wood={i: describe(i) for i in range(38, 87)},
    groups={},
)
for group in ("zero", "clean", "noise"):
    profile = profiles["I1-ode50-" + group + "-20261207"]
    model = I1Predictor(profile, device="cuda")
    if group == "zero":
        legacy, costs, first_cost = baseline(model, pairs, pixels, sends, start)
        assert legacy["max_ema_joint_rad_error"] == legacy["max_ema_width_mm_error"] == 0
        out["old_zero"] = legacy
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
            indexes.append((j, k))
            return ans

    p0 = simulate(Inspect(), latest_window, pairs, pixels, start, costs, first_cost)
    # Keep q and anchor fixed. Compare a naturally centered early wrist history
    # from this very run with the observed left-shifted history.
    # Recompute with the last fully issued command already available when
    # the image arrived. This removes the future dispatch anchor mismatch.
    earlier = np.searchsorted(np.asarray(out["finished"]), stamps, side="right") - 1
    at_image = []
    at_measured = []
    for i in range(40, 87):
        x, state, _ = field(i)
        cmd = np.asarray(sent[earlier[i]]["sent"], np.float32)
        at_image.append(run(model, x, state, cmd)[:, :6].tolist())
        at_measured.append(run(model, x, state, state)[:, :6].tolist())
    alternatives = {}
    for i in (55, 56, 60, 64, 65, 70, 72, 75, 80, 83, 86):
        x, q, a = field(i)
        y, _, _ = field(50)
        variants = {}
        for key, views in [("wrist", [1]), ("overhead", [0]), ("both", [0, 1])]:
            z = x.copy()
            z[:, views] = y[:, views]
            variants[key] = run(model, z, q, a).tolist()
        alternatives[i] = variants
    out["groups"][group] = dict(
        sha=profile["sha256"],
        forecast=forecast.tolist(),
        indexes=indexes,
        variants=alternatives,
        at_image=at_image,
        at_measured=at_measured,
    )
    model = None
print(json.dumps(out, allow_nan=False))
