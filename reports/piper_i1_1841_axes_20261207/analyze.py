"""Project I1 six-axis targets onto the local tabletop direction of wrist-image left."""

from pathlib import Path
import json, sys
import numpy as np

# The PiPER SDK's 0x01 DH convention, also used in the archived B1 analyses.
DH = (
    (0.0, 0.0, 0.0, 123.0),
    (-172.22, -90.0, 0.0, 0.0),
    (-102.78, 0.0, 285.03, 0.0),
    (0.0, 90.0, -21.98, 250.75),
    (0.0, -90.0, 0.0, 0.0),
    (0.0, 90.0, 0.0, 91.0),
)
# Nominal geometry for scoring only. This earlier B1 estimate is not an I1 calibration.
TIP_MM = (11.359578220352521, 2.539541747091103, 198.68010113799787)


def pose_mm(joints, tip=TIP_MM):
    shape = joints.shape[:-1]
    x, y, z = np.broadcast_to(tip, (*shape, 3)).transpose(-1, *range(len(shape)))
    for index, (offset, twist, length, height) in reversed(list(enumerate(DH))):
        theta = joints[..., index] + np.deg2rad(offset)
        c, s = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(np.deg2rad(twist)), np.sin(np.deg2rad(twist))
        across = s * x + c * y
        x, y, z = (
            c * x - s * y + length,
            ca * across - sa * (z + height),
            sa * across + ca * (z + height),
        )
    return np.stack((x, y, z), axis=-1)


def rotation(q):
    origin = pose_mm(q, (0, 0, 0))
    return np.stack([pose_mm(q, v) - origin for v in np.eye(3)], axis=-1)


d = json.loads(Path(sys.argv[1]).read_bytes())
cam = d["camera"]
q, prev, sent, actual = [np.array(d[k])[:, :6] for k in ["q", "previous", "sent", "measured"]]
ts, tx, finish = [(np.array(d[k]) - d["start"]) / 1e9 for k in ["stamps", "sends", "finished"]]
step = np.array(d["step"])
ids = np.arange(len(step))


def axis(q):
    axes = rotation(q) @ np.array(cam["R"])
    ray = axes @ np.array([35 / cam["f"], 135 / cam["f"], 1.0])
    x = axes[..., :2, 0] - ray[..., :2] * (axes[..., 2, 0] / ray[..., 2])[..., None]
    return -x / np.linalg.norm(x, axis=-1, keepdims=True)


left = axis(q)


def proj(to, base, unit, tip=TIP_MM):
    return ((pose_mm(to, tip) - pose_mm(base, tip))[..., :2] * unit).sum(axis=-1)


def rnd(x):
    return np.round(np.asarray(x, dtype=float), 4).tolist()


def scalar(x):
    return round(float(x), 4)


def measure(a):
    a = np.asarray(a)
    return dict(
        count=len(a),
        positive=int((a > 0).sum()),
        over_one=int((a > 1).sum()),
        below_negative_one=int((a < -1).sum()),
        median=scalar(np.median(a)),
        span=rnd([a.min(), a.max()]),
    )


def partition(arr):
    return {f"{a}-{b}": measure(arr[a : b + 1]) for a, b in [(50, 54), (55, 59), (60, 69), (70, 86)]}


def parts(u, v, orient):
    # Midpoint quadrature of each joint's contribution along the endpoint chord.
    eps = 1e-5
    path = u + (np.arange(200)[:, None] + 0.5) / 200 * (v - u)
    jac = np.array([np.mean(proj(path + h, path - h, orient)) / (2 * eps) for h in np.eye(6) * eps])
    answer = jac * (v - u)
    assert abs(answer.sum() - proj(v, u, orient)) < 0.001
    return answer


sync = np.searchsorted(finish, ts, side="right") - 1
assert (sync[40:] >= 0).all()
rawq = pose_mm(q)
assert np.allclose(np.linalg.det(rotation(q)), 1)
assert np.allclose(prev[1:], sent[:-1])
u = np.array([d["wood"][str(i)]["visible_wood_center_px"][0] for i in range(38, 87)])
tracked = range(50, 71)
side = proj(q[50:71], q[50], left[50])
cor = np.corrcoef(side, u[12:33])[0, 1]
actual_age = []
for i in [50, 55, 60, 64, 65, 70, 75, 80, 86]:
    j = int(sync[i])
    future = ids[(ids >= i) & (ids < i + 8) & (step == 0)]
    k = int(future[0]) if len(future) else None
    actual_age.append(
        dict(
            index=i,
            frame_s=scalar(ts[i]),
            current_sent=j,
            source_frame=int(j - step[j]),
            first_solve_including_image=k,
            first_send_s=scalar(tx[k]) if k is not None else None,
            delay_ms=scalar((tx[k] - ts[i]) * 1000) if k is not None else None,
            movement_before_first_use_mm=scalar(proj(actual[k], q[i], left[i]))
            if k is not None
            else None,
            wood_x=scalar(u[i - 38]),
            finger_center=float(np.mean(d["wood"][str(i)]["finger_edges_px"])),
            left_xy=rnd(left[i]),
        )
    )
periods = {}
for lo, hi in [(50, 70), (55, 70), (60, 70), (70, 86), (50, 86)]:
    u0 = left[lo]
    i, j = sync[lo], sync[hi]
    part = parts(q[lo], q[hi], u0)
    periods[f"{lo}-{hi}"] = dict(
        actual_mm=scalar(proj(q[hi], q[lo], u0)),
        command_mm=scalar(proj(sent[j], sent[i], u0)),
        command_indices=[int(i), int(j)],
        joint_change_deg=rnd(np.degrees(q[hi] - q[lo])),
        joint_contribution_mm=rnd(part),
        max_tracking_at_image_deg=rnd(
            np.abs(np.degrees(sent[sync[lo : hi + 1]] - q[lo : hi + 1])).max(axis=0)
        ),
        tool_length_check_mm=[scalar(proj(q[hi], q[lo], u0, (*TIP_MM[:2], z))) for z in [150, 199, 240]],
    )
out = dict(
    source=d["receipt"],
    calibration_sha256=d["camera_hash"],
    replay_sha256=d["helpers_sha"],
    old_zero=d["old_zero"],
    timeline=actual_age,
    measured=periods,
    wood_fk_correlation_50_70=scalar(cor),
    groups={},
)
for name, g in d["groups"].items():
    f = np.asarray(g["forecast"])[:, :, :6]
    original = proj(f[:, -1], prev, left)
    vf = np.asarray(g["at_image"])
    mf = np.asarray(g["at_measured"])
    synced = np.r_[np.full(40, np.nan), proj(vf[:, -1], sent[sync[40:]], left[40:])]
    measured = np.r_[np.full(40, np.nan), proj(mf[:, -1], q[40:], left[40:])]
    ix = ids - step
    raw = f[ix, step]
    if name == "zero":
        assert np.max(np.abs(np.rad2deg(raw[64:, 3:] - sent[64:, 3:]))) < 0.001
    selected = {
        i: dict(offset=k, lateral_mm=scalar(proj(f[i - k, k], prev[i - k], left[i - k])))
        for i, k in g["indexes"]
        if i >= 48 and k == 0
    }
    checkpoints = {}
    for i in (50, 55, 56, 60, 62, 64, 65, 70, 72, 75, 80, 83, 86):
        check = dict(
            original_anchor_mm=scalar(original[i]),
            synchronized_mm=scalar(synced[i]),
            measured_anchor_mm=scalar(measured[i]),
            joint_change_deg=rnd(np.degrees(vf[i - 40, -1] - sent[sync[i]])),
            synchronized_eight_steps_mm=rnd(proj(vf[i - 40], sent[sync[i]], left[i])),
            original_eight_steps_mm=rnd(proj(f[i], prev[i], left[i])),
        )
        if str(i) in g["variants"]:
            check["effect_of_observed_vs_frame50_mm"] = {
                k: scalar(proj(f[i, -1], np.array(z)[-1, :6], left[i]))
                for k, z in g["variants"][str(i)].items()
            }
        checkpoints[i] = check
    sensitivity = {}
    for z in [150, 199, 240]:
        lat = proj(vf[:, -1], sent[sync[40:]], left[40:], (*TIP_MM[:2], z))
        sensitivity[z] = {
            f"{a}-{b}": scalar(np.median(lat[a - 40 : b - 39]))
            for a, b in [(55, 59), (60, 69), (70, 86)]
        }
    out["groups"][name] = dict(
        ema_sha256=g["sha"],
        counts=dict(windows=len(f), p0_queries=len(g["indexes"])),
        original=partition(original),
        synced=partition(synced),
        measured=partition(measured),
        tool_length_sensitivity=sensitivity,
        checkpoints=checkpoints,
        p0_blocks=[dict(index=i, projected_eighth_mm=scalar(original[i])) for i in selected],
    )
print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))
