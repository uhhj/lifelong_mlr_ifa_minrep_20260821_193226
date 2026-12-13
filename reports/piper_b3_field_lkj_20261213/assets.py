"""Load frozen B3 archives and reference geometry. The sole argument is the state5 experiment directory."""

from pathlib import Path
import sys, json, hashlib, time
import numpy as np

root = Path(sys.argv[1])
old = root.parent / "b3_drawer_state4_20261209"
work = root.parents[1] / "agilex_data_tools"
station = work / "piper_test_console_pika_b1_full_v1"
logs = work / "policy_runs"
sys.path.insert(0, str(station))
from i1_eef_ik import fk


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]


def runs():
    for p in sorted(logs.glob("20261213_*_B3-Drawer-*-20261213.jsonl")):
        events = rows(p)
        if any(r["event"] == "start" for r in events):
            yield p, events


marks = [r for r in read(root / "variants/J/phase_marks.json") if r["split"] == "train"]
state = np.load(old / "cache/state.npy", mmap_mode="r")
stamps = np.load(old / "cache/stamps_ns.npy", mmap_mode="r")
command = np.load(old / "cache/command.npy", mmap_mode="r")
assert len(marks) == 50


def poses(q):
    a = np.asarray(q, float)
    return fk(a[..., :6])


def trained(k):
    return poses(state[[r[k] for r in marks]])[0]


dxy = (trained("release") - trained("close"))[:, :2]
A = np.median(dxy / np.linalg.norm(dxy, axis=1, keepdims=True), axis=0)
A /= np.linalg.norm(A)
P = np.array([[A[0], -A[1], 0], [A[1], A[0], 0], [0, 0, 1]])


def rot(R, Q):
    return np.rad2deg(
        np.arccos(np.clip((np.trace(np.swapaxes(R, -1, -2) @ Q, axis1=-1, axis2=-2) - 1) / 2, -1, 1))
    )


def events_data(p, e):
    t0 = next(r for r in e if r["event"] == "start")["mono_ns"]
    stamps0 = (e[0]["wall_ns"] + t0 - e[0]["mono_ns"]) / 1e9
    s = [r for r in e if r.get("mode") == "execute" and r.get("sent")]
    times = np.array([r["mono_ns"] - t0 for r in s]) * 1e-9
    saved = [r for r in rows(p.with_suffix("") / "inputs.jsonl") if r["mode_at_query"] == "execute"]
    data = {r["stamp"]: r for r in saved}
    plan = [data[z["stamp"]]["plan"] for z in s]
    assert all(
        np.array_equal(z["p"], data[z["stamp"]]["p"])
        and z["sent"][6] == (30 if x["jaw_intent"] in ("CLOSE", "HOLD") else 70)
        for z, x in zip(s, plan)
    )
    assert e[0]["policy"]["sha256"] == read(station / "profiles.json")[e[0]["task"]]["sha256"]
    q, m, raw, sent = [
        np.array([z[k] for z in s], float) for k in ["q", "measured_at_send", "p", "sent"]
    ]
    return s, t0, stamps0, times, saved, data, plan, q, m, raw, sent


def brief(n):
    return np.round(n, 2).tolist()
