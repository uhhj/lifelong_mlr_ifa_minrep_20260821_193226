"""Measure B1 start poses and lateral motion from archived feedback only."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist


def read(path):
    return json.loads(path.read_bytes())


def quantiles(values):
    levels = dict(min=0, p10=10, q1=25, median=50, q3=75, p90=90, max=100)
    return {name: np.round(np.percentile(values, level, axis=0), 3).tolist()
            for name, level in levels.items()}


def evaluate(work, domain, pose, trial):
    diagnostics = work / "offline_diagnostics"
    sys.path.insert(0, str(diagnostics / "b1_spatial_ablation_20261121_2034"))
    from fit_gripper import flange

    cache = diagnostics / "b1_native_roi_imagenet74_20261203/ode_cache"
    metadata = read(cache / "metadata.json")
    assert metadata["manifest_sha256"] == domain["manifest_sha256"]
    state = np.load(cache / "state.npy", mmap_mode="r")
    labels = {row["id"]: row for row in domain["train"]}
    with trial.with_suffix(".jsonl").open("rb") as stream:
        config = json.loads(next(stream))
        start_ns = next(row["mono_ns"] for row in map(json.loads, stream) if row["event"] == "start")
    tip = np.array(config["policy"]["safety_envelope"]["flange_tip_mm"])

    def tcp(joints_deg):
        matrix = flange(np.atleast_2d(joints_deg).astype(float))
        return matrix[:, :3, 3] + matrix[:, :3, :3] @ tip

    with (trial / "inputs.jsonl").open("rb") as stream:
        execution = [row for row in map(json.loads, stream) if row["mode_at_query"] == "execute"]
    live_joints = np.rad2deg([row["q"][:6] for row in execution])
    live_xyz = tcp(live_joints)
    lowest = int(np.argmin(live_xyz[:, 2]))
    radial = np.array(pose["base_xy_radial_unit"])
    lateral = np.array([-radial[1], radial[0]])
    calibration = np.array(domain["matrix"])

    def wood_xy(pixel):
        return np.r_[pixel, 1.] @ calibration

    center_xy = wood_xy([247, 342])
    # Median of valid block localizations in the archived Dec 4 field run.
    live_uv = np.array([246.81637573242188, 344.7821922302246])
    live_wood = wood_xy(live_uv)
    live_side = (live_xyz[:, :2] - live_wood) @ lateral

    records = []
    for episode in metadata["episodes"]:
        eid = episode["id"]
        label = labels[eid]
        start, stop = episode["start"], episode["stop"]
        close, contact = label["close_index"], label["contact_index"]
        assert 0 <= min(close, contact) and start + max(close, contact) < stop
        sample = state[[start, start + close, start + contact]].astype(float)
        joints = np.rad2deg(sample[:, :6])
        xyz = tcp(joints)
        block = wood_xy(label["uv"])
        relative = (xyz[:, :2] - block) @ lateral
        path = tcp(np.rad2deg(state[start:start + close + 1, :6].astype(float)))
        movement = relative[1] - relative[0]
        records.append(dict(
            id=eid, uv=label["uv"], q0=joints[0].tolist(), xyz0=xyz[0].tolist(),
            initial_open_mm=float(sample[0, 6]), center_distance_mm=float(np.linalg.norm(block - center_xy)),
            start_lateral_to_block=float(relative[0]), end_lateral_to_block=float(relative[1]),
            contact_lateral_to_block=float(relative[2]), signed_lateral_mm=float(movement),
            close_xyz=xyz[1].tolist(), contact_xyz=xyz[2].tolist(),
            absolute_lateral_mm=float(abs(movement)), travel_lateral_mm=float(np.abs(np.diff(path[:, :2] @ lateral)).sum()),
            contact_lateral_mm=float(relative[2] - relative[0])))

    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids)) == len(labels) == 74
    nov = np.array([eid.startswith("20261123_") for eid in ids])
    dec = np.array([eid.startswith("20261202_") for eid in ids])
    assert nov.sum() == 50 and dec.sum() == 24 and (nov | dec).all()
    q = np.array([r["q0"] for r in records])
    xyz = np.array([r["xyz0"] for r in records])
    uv = np.array([r["uv"] for r in records])
    start_side = np.array([r["start_lateral_to_block"] for r in records])
    radius = np.array([r["center_distance_mm"] for r in records])
    nearest = np.argsort(radius, kind="stable")
    nearest3 = np.argsort(np.linalg.norm(uv - live_uv, axis=1), kind="stable")[:3]
    joint_difference = cdist(q, q, metric="chebyshev")
    tcp_distance = cdist(xyz, xyz)
    cohorts = dict(all=np.arange(len(ids)), nov=np.flatnonzero(nov), dec=np.flatnonzero(dec),
                   nearest10=nearest[:10], nearest14=nearest[:14], within10mm=np.flatnonzero(radius <= 10),
                   field_nearest3=nearest3)

    def cluster(indices, distance_mm, angle_deg):
        pairs = np.ix_(indices, indices)
        within = (tcp_distance[pairs] <= distance_mm) & (joint_difference[pairs] <= angle_deg)
        anchor = min(range(len(indices)), key=lambda i: (
            -int(within[i].sum()), np.median(tcp_distance[indices[i], indices[within[i]]]), ids[indices[i]]))
        members = indices[within[anchor]]
        median = np.median(q[members], axis=0)
        point = tcp(median)[0]
        median_side = (point[:2] - center_xy) @ lateral
        return dict(n=len(members), n_nov=int(nov[members].sum()), n_dec=int(dec[members].sum()),
                    medoid=ids[indices[anchor]], q50=median.tolist(), xyz_at_q50=point.tolist(),
                    ids=[ids[i] for i in members],
                    field_minus_median_start_lateral_mm=float(live_side[0] - median_side),
                    q50_minus_nearest3_object_relative_start_lateral_mm=float(median_side - np.median(start_side[nearest3])),
                    max_q50_distance_tcp_to_core_mm=float(np.linalg.norm(xyz[members] - point, axis=1).max()))

    groups = {}
    for name, indices in cohorts.items():
        groups[name] = dict(n=len(indices), n_nov=int(nov[indices].sum()), n_dec=int(dec[indices].sum()),
                            joints_deg=quantiles(q[indices]), tcp_mm=quantiles(xyz[indices]),
                            positive=sum(records[i]["signed_lateral_mm"] > 0 for i in indices),
                            field_start_lat_minus_expert_start_lat_median=float(live_side[0] - np.median(start_side[indices])),
                            clusters={f"{p}mm_{j}deg": cluster(indices, p, j) for p, j in ((10, 3), (15, 5), (20, 5), (30, 8))})
        for stat, column in (("lateral_signed_mm", "signed_lateral_mm"), ("lateral_absolute_mm", "absolute_lateral_mm"),
                             ("lateral_path_mm", "travel_lateral_mm"), ("lateral_to_contact_mm", "contact_lateral_mm")):
            groups[name][stat] = quantiles([records[i][column] for i in indices])

    matched = []
    for i in nearest3:
        record = records[i]
        contact_xyz = np.array(record["contact_xyz"])
        low_contact_xy = (live_xyz[lowest, :2] - live_wood) - (contact_xyz[:2] - wood_xy(uv[i]))
        matched.append(dict(id=ids[i], block_sep_px=float(np.linalg.norm(uv[i] - live_uv)),
                            initial_tip_distance_mm=float(np.linalg.norm(xyz[i] - live_xyz[0])),
                            q0=q[i].tolist(), relative_lateral_gap=float(live_side[0] - start_side[i]),
                            live_minus_demo_start_xyz_mm=(live_xyz[0] - xyz[i]).tolist(),
                            signed_lateral_travel=record["signed_lateral_mm"],
                            low_minus_expert_close_lateral_mm=float(live_side[lowest] - record["end_lateral_to_block"]),
                            low_minus_expert_contact_lateral_mm=float(live_side[lowest] - record["contact_lateral_to_block"]),
                            low_minus_expert_contact_radial_mm=float(low_contact_xy @ radial),
                            low_minus_expert_contact_z_mm=float(live_xyz[lowest, 2] - contact_xyz[2])))
    return dict(manifest=metadata["manifest_sha256"], flange_tip_mm=tip.tolist(), lateral_unit=lateral.tolist(),
                trial_first_deg=live_joints[0].tolist(), trial_first_xyz=live_xyz[0].tolist(),
                low_time_s=(execution[lowest]["stamp"] - start_ns) / 1e9, live_move_to_low_lateral_mm=float(live_side[lowest] - live_side[0]),
                nearest3=matched, cohorts=groups, episodes=records)


if __name__ == "__main__":
    work, domain, pose, trial, output = map(Path, sys.argv[1:])
    result = evaluate(work, read(domain), read(pose), trial)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
