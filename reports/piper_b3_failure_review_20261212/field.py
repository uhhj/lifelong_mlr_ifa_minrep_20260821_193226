"""Read-only analysis of B3 drawer executions through 2026-12-10. Supply the private project root as the first argument."""

import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines(keepends=True) if s.endswith(b"\n")]


def read_run(t):
    (p,) = logs.glob("20261210_" + t + "_*B3*.jsonl")
    e = rows(p)
    s = next(r for r in e if r["event"] == "start")
    a = [r for r in e if r.get("sent") and r.get("mode") == "execute"]
    return p, e, s, a


project = Path(sys.argv[1])
work = project / "agilex_data_tools"
station = work / "piper_test_console_pika_b1_full_v1"
logs = work / "policy_runs"
sys.path.insert(0, str(station))
from i1_eef_ik import fk

base = project / "offline_diagnostics/b3_drawer_state4_20261209"
cache = base / "cache"


def load(p):
    return json.loads(p.read_bytes())


meta = load(cache / "metadata.json")["episodes"]
phases = {e["episode"]: e["visual_phase_rows"] for e in load(base / "audit/episode_audit.json")}
train = [e for e in meta if e["split"] == "train"]


def bound(ep, name):
    return ep["start"] - ep["source_rows_inclusive"][0] + phases[ep["episode_id"]][name]


state = np.load(cache / "state.npy", mmap_mode="r")
ns = np.load(cache / "stamps_ns.npy", mmap_mode="r")
ci = [bound(e, "closing") for e in train]
ri = [bound(e, "release") for e in train]
refs = fk(state[ci, :6].astype(float))[0]
travel = (fk(state[ri, :6].astype(float))[0] - refs)[:, :2]
axis = np.median(travel / np.linalg.norm(travel, axis=1, keepdims=True), axis=0)
axis /= np.linalg.norm(axis)
ref_i = next(i for i, e in enumerate(train) if e["episode_id"] == "20261209_203552_2572636")
ref = refs[ref_i]


def pull(x):
    return x[..., :2] @ axis


def vals(x):
    return np.asarray(x, dtype=float).round(4).tolist()


def pct(x):
    return vals(np.percentile(x, [10, 50, 90], axis=0))


def xyz(a, k):
    return fk(np.array([r[k][:6] for r in a]))[0]


def nearest(x, reference):
    return int(np.argmin(np.linalg.norm(x - reference, axis=1)))


def times(a, s):
    return np.array([(r["mono_ns"] - s["mono_ns"]) / 1e9 for r in a])


def earliest(v):
    i = np.flatnonzero(v)
    return int(i[0]) if len(i) else None


def record(ts):
    p, e, s, a = read_run(ts)
    h = e[0]
    config = h["gripper_control"]
    usb = h["gripper_transport"]["transport"] == "USB serial"
    t = times(a, s)
    pred, sent, actual, observed = [xyz(a, k) for k in ("p", "sent", "measured_at_send", "q")]
    w = np.asarray([r["measured_at_send"][6] for r in a])
    both = np.asarray([r["p"][6] for r in a])
    goal = np.asarray([r["sent"][6] for r in a])
    j = nearest(actual, ref)
    close = earliest(goal == config.get("close_mm")) if usb else earliest(goal < 40)
    chunks = [r["i1_plan"] for r in a]
    wall = datetime.datetime.fromtimestamp(
        (h["wall_ns"] + s["mono_ns"] - h["mono_ns"]) / 1e9, datetime.timezone(datetime.timedelta(hours=8))
    ).isoformat(timespec="milliseconds")

    def dt(i):
        return None if i is None else vals(t[i])

    def at(i):
        d = actual[i] - ref
        return dict(
            index=i,
            time=dt(i),
            feedback=vals(w[i]),
            prediction=vals(both[i]),
            goal=vals(goal[i]),
            lateral_inward_z_mm=vals([d[:2] @ [-axis[1], axis[0]], -pull(d), d[2]]),
        )

    final = e[-1]
    mode = config["mode"]
    phase = pull(pred[j:] - observed[j:])
    d = np.linalg.norm(actual[:, None] - refs[None, :], axis=2)
    closest = d.min(axis=0)
    out = dict(
        start=wall,
        window=ts,
        model=h["task"].split("-")[2],
        usb=usb,
        mode=mode,
        open_mm=config.get("open_mm"),
        close_mm=config.get("close_mm"),
        stop=final["detail"].split("；")[0],
        outcome=final.get("outcome"),
        n=len(a),
        s=vals(t[-1]),
        initial=vals(s["initial"][6]),
        min_width=vals(w.min()),
        near=at(j),
        distance=vals(d[j, ref_i]),
        min_distance_to_any=vals(closest.min()),
        median_of_nearest=vals(np.median(closest)),
        after=vals(pull(actual[-1] - actual[j])),
        outward_max=vals(max(pull(actual[j:] - actual[j]))),
        post_frames=len(phase),
        post_inward=int(sum(phase < 0)),
        pred_to_sent_max_mm=vals(np.linalg.norm(pred - sent, axis=1).max()),
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    )
    if usb:
        changed = np.flatnonzero(np.r_[True, np.diff(goal) != 0])
        assert list(changed) == [i for i, r in enumerate(a) if r.get("pika_write_sent")]
        out.update(
            writes=len(changed),
            early_close=bool(close is not None and close < j),
            first_close_s=dt(close),
            closures=int(sum(goal[changed] == config["close_mm"])),
        )
    if ts in ["213027", "214114"]:
        ids = np.flatnonzero(np.r_[True, np.diff(goal) != 0]) if usb else []
        out.update(
            end=at(-1),
            end_s=vals((e[-1]["mono_ns"] - s["mono_ns"]) * 1e-9),
            min=at(int(w.argmin())),
            start_mm_pct=pct(state[[z["start"] for z in train], 6]),
            start_ref_mm=vals(state[train[ref_i]["start"], 6]),
            at_3s=at(int(np.argmin(abs(t - 3)))),
            post_pred_sent_actual_mm=vals([pull(k[-1] - k[j]) for k in (pred, sent, actual)]),
            after_shorter_than_19=int(sum(w[j:] <= 19)),
            post_signed_pred_mm=pct(phase),
            near_demo_count_before=int((d.argmin(axis=0) <= j + 10).sum()),
            median_near_time=vals(np.median(t[d.argmin(axis=0)])),
            post_from_each_close_mm=pct(pull(actual[-1] - actual[d.argmin(axis=0)])),
            pred_under_50=int(sum(both < 50)),
            width_prediction_range=vals([both.min(), both.max()]),
            min_after=vals(w[j:].min()),
            width_at_image_min=vals(min(r["q"][6] for r in a)),
            image_age_ms=pct([(r["mono_ns"] - r["stamp"]) * 1e-6 for r in a]),
            use_blocks=len(set(b["chunk_stamp"] for b in chunks)),
        )
        if usb:
            assert all(
                (r["sent"][6] == (15 if r["p"][6] < 50 and r["p"][6] < r["measured_at_send"][6] else 50))
                and r["sent_ids"] == [341, 342, 343]
                for r in a
            )
            durations = [(t[l] - t[i]) for i, l in zip(ids, ids[1:]) if goal[i] == 15]
            out.update(
                first_close=at(int(ids[1])),
                writes_before_near=int(sum(ids < j)),
                close_before_near=int(sum((ids < j) & (goal[ids] == 15))),
                hold_ms_pct=pct(np.array(durations) * 1e3),
                hold_ms_range=vals([min(durations) * 1000, max(durations) * 1000]),
                switches=[at(int(i)) for i in ids],
                last_decisions=[at(i) for i in range(len(a) - 6, len(a))],
                feedback_age_ms=pct(
                    [(r["mono_ns"] - r["measured_at_send_ns"]["gripper_ns"]) * 1e-6 for r in a]
                ),
                would_close_without_feedback_count=int(sum((both < 50) & (goal == 50))),
                pre_near_pred_pct=pct(both[:j]),
                image_vs_send_disagreements=int(
                    sum((both < 50) & ((both < w) != (both < np.array([r["q"][6] for r in a]))))
                ),
            )
        else:
            out.update(fault=[r for r in e if r["event"] == "target_guard_fault"][-1]["axes"])
    return out


def evaluate():
    rec = []
    for p in sorted(logs.glob("20261210_*B3*.jsonl")):
        if p.name[9:15] > "214114":
            continue
        if any(r["event"] == "start" for r in rows(p)):
            rec.append(record(p.name[9:15]))
    demos = []
    for ep, c, r in zip(train, ci, ri):
        tip = fk(state[c : r + 1, :6].astype(float))[0]
        dist = pull(tip - tip[0])
        k = earliest(dist >= 10)
        l = earliest(state[c : c + k + 1, 6] <= 19)
        demos.append(
            [
                state[c, 6],
                state[c + k, 6],
                (ns[c + k] - ns[c]) / 1e9,
                dist[-1],
                (ns[c + l] - ns[c]) / 1e9 if l is not None else np.nan,
                dist.min(),
                state[ep["start"], 6],
            ]
        )
    return dict(
        records=rec,
        train_count=len(train),
        demo_p10_p50_p90=vals(np.nanpercentile(demos, [10, 50, 90], axis=0)),
        demo_reached_19=int(np.isfinite(np.array(demos)[:, 4]).sum()),
        axis=vals(axis),
        ref_xyz=vals(ref),
    )


if __name__ == "__main__":
    print(json.dumps(evaluate(), ensure_ascii=False))
