"""Inspect the saved preview feedback and exercise kinematics without hardware."""

import base64
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha(path.read_bytes())


def main(base):
    snapshot = read(base / "b1_stability_preview_inputs_private.json")
    probe = read(base / "b1_stability_preview_probe_private.json")
    installed = base / "b1_coupled_stability_installed_1201"
    candidate = base / "b1_coupled_stability_candidate_1201"
    guard = base / "gate1127/original"
    kinematics = base / "repeat_alignment_review"
    sys.path[:0] = list(map(str, (installed, candidate, guard, kinematics)))
    from b1_approach_motion import ApproachMotion
    from b1_coupled_approach import Approach, joint_horizon, tcp
    from bus import TargetGuardFault
    from catalog import outside_start
    from fit_gripper import flange

    expected = {"runner.py": installed, "b1_coupled_live.py": installed, "b1_approach_motion.py": installed,
                "b1_coupled_approach.py": candidate, "b1_pairing.py": installed, "bus.py": guard}
    assert {name: digest(root / name) for name, root in expected.items()} == snapshot["hashes"]
    old = read(base / "b1_coupled_latest_field_private.json")["capture"]["main"]
    raw = base64.b64decode(old["base64"], validate=True)
    assert sha(raw) == old["sha256"]
    archive = [json.loads(line) for line in raw.splitlines()]
    [kin_sha] = [value for name, value in archive[0]["policy"]["alignment"]["files"].items()
                 if name.endswith("/fit_gripper.py")]
    assert digest(kinematics / "fit_gripper.py") == kin_sha
    reference = next(row for row in archive if row.get("sent") is not None)
    real = np.asarray(reference["q"])
    fk = flange(np.degrees(real[:6]))
    tool = fk[:3, :3].T @ (reference["tip_xyz_mm"] - fk[:3, 3])

    def spectrum(q):
        _, rotation = tcp(q, flange, tool)

        def weighted_pose(x):
            xyz, frame = tcp(x, flange, tool)
            d = rotation.T @ frame
            skew = np.stack((d[..., 2, 1]-d[..., 1, 2], d[..., 0, 2]-d[..., 2, 0], d[..., 1, 0]-d[..., 0, 1]), axis=-1)
            return np.concatenate((xyz, 50*skew), axis=-1)

        delta = np.eye(7)[:6]*1e-5
        matrix = ((weighted_pose(q+delta)-weighted_pose(q-delta))/2e-5).T
        return np.linalg.svd(matrix, compute_uv=False)

    def reconstruct(q, displacement):
        try:
            joint_horizon(q, displacement, flange, tool, steps=1)
        except ValueError as exc:
            assert str(exc) == "B1 approach pose cannot be reconstructed"
            return False
        return True

    runs = []
    target_shifts = np.vstack((np.eye(3)[:2], -np.eye(3)[:2])) * 4
    for run in snapshot["runs"]:
        assert run["events"] == ["preview", "end"] and run["sample_count"] == 7
        sample = run["samples"][-1]
        assert sample["mode_at_query"] == "preview" and set(sample["cameras"]) == {"external", "wrist"}
        assert sample["feedback_ns"]["joint_last_ns"] and sample["feedback_ns"]["gripper_ns"]
        q = np.asarray(sample["q"])
        singular = spectrum(q)
        point = dict(time=run["run"].split("_")[1], log_sha256=run["log_sha256"],
                     archived_input_pairs=run["sample_count"], mode=sample["mode_at_query"],
                     feedback_deg=np.degrees(q[:6]).round(3).tolist(), gripper_mm=round(float(q[6]), 2),
                     detail=run["end"]["detail"], outside_start=outside_start(q, run["header"]["policy"]),
                     jacobian_rank=int(sum(singular > 1e-5)), min_singular_value=float(singular[-1]))
        if "cannot be reconstructed" in point["detail"]:
            assert run["header"]["b1_coupled_approach"]["motion"] == "fixed-z-bridge-v2"
            assert all(row["q"] == sample["q"] for row in run["samples"])
            assert point["jacobian_rank"] == 5
            point["half_mm_test_ik_ok_pos_x_pos_y_neg_x_neg_y"] = [reconstruct(q, v) for v in target_shifts]
            assert not all(point["half_mm_test_ik_ok_pos_x_pos_y_neg_x_neg_y"])
        else:
            try:
                ApproachMotion().predict(Approach("hold_wrist", np.zeros(3)), q, q, 1/30, None, flange, tool)
            except TargetGuardFault as exc:
                axes = [violation["axis"] for violation in exc.violations]
                assert axes == ["J2", "J3"] and str(exc) == point["detail"]
                point["reproduced_axes"] = axes
            else:
                raise AssertionError("Expected the measured range guard to reject this feedback")
        runs.append(point)
    assert len(runs) == 4
    ref = spectrum(real)
    assert sum(ref > 1e-5) == 6 and all(reconstruct(real, v) for v in target_shifts)
    [can] = probe["can"]
    [serial] = probe["serial"]
    return dict(remote_observed_at=probe["observed"], detail_observed_at=snapshot["time"],
                source_hashes=snapshot["hashes"], preview_runs=runs,
                reference=dict(jacobian_rank=6, min_singular_value=float(ref[-1]), all_four_directions_solve=True),
                can=dict(state=can["linkinfo"]["info_data"]["state"], bitrate=can["linkinfo"]["info_data"]["bittiming"]["bitrate"]),
                pika_serial_accessible=serial["accessible"], active_worker_count=sum(bool(p["role"]) for p in probe["running"]),
                hardware_started=False, station_modified=False)


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), ensure_ascii=False, indent=2))
