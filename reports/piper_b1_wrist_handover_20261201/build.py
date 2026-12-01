"""Assemble an offline B1 handover candidate against authenticated installed files."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def replace(source, edits):
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError(f"Unexpected B1 source near {old}")
        source = source.replace(old, new)
    return source


def references(features):
    data = {key: row for group in features["calibration"].values() for key, row in group.items()}
    contacts, views = [], []
    ceiling = max(row["contact_xyz"][2] for row in data.values())
    for row in data.values():
        contact = np.asarray(row["contact_xyz"])
        eligible = [frame for frame in row["rows"]
                    if frame["pixels"] is not None and frame["xyz"][2]-contact[2] >= 18
                    and np.linalg.norm(np.asarray(frame["xyz"][:2])-contact[:2]) <= 14]
        if eligible:
            highest = max(eligible, key=lambda frame: frame["xyz"][2])
            contacts.append(contact.tolist())
            views.append([highest["xyz"][2], *highest["up"]])
    return dict(contact_xy_z=contacts, view_z_up=views, highest_contact_z=ceiling)


def build(root, target):
    motion = REPORTS / "piper_b1_bounded_fine_alignment_20261201"
    fixed = read(motion / "evidence.json")
    installed = read(REPORTS / "piper_b1_preview_pose_readout_20261201/evidence.json")
    old = root / "b1_coupled_stability_candidate_1201"
    hashes = installed["unchanged_source_hashes"]
    parts = {}
    for name in ("b1_coupled_live.py", "b1_coupled_approach.py", "b1_coupled_calibration.json", "b1_height_preview.py",
                 "b1_height_calibration.json", "b1_pairing.py"):
        data = (old / name).read_bytes()
        assert digest(data) == hashes[name]
        parts[name] = data
    parts["b1_approach_motion.py"] = (motion / "b1_approach_motion.py").read_bytes()
    assert digest(parts["b1_approach_motion.py"]) == fixed["candidate_sha256"]
    runner = root / "b1_preview_pose_readout_staged_1201/runner.py"
    parts[runner.name] = runner.read_bytes()
    assert digest(parts[runner.name]) == installed["installed"][runner.name]
    feature_path = root / "b1_shared_height_features_private.json"
    features = feature_path.read_bytes()
    origin = read(REPORTS / "piper_b1_coupled_approach_20261201/evidence.json")
    assert digest(features) == origin["source_hashes"]["features"]
    table = references(json.loads(features))
    data = json.dumps(table, separators=(",", ":"), allow_nan=False).encode()
    parts["b1_wrist_handover.json"] = data
    parts["b1_wrist_handover.py"] = (HERE / "b1_wrist_handover.py").read_bytes()
    parts["b1_height_preview.py"] = replace(parts["b1_height_preview.py"].decode(), (
        ('        if include_geometry:\n            result["geometry"] = row',
         '''        if include_geometry:
            result["geometry"] = row
            result["observed_face"] = face
            result["observation_support"] = box if not support and not direct else None'''),
    )).encode()
    edits = (
        ('from b1_coupled_approach import plan, tcp', 'from b1_coupled_approach import Approach, plan, tcp'),
        ('from wrist_cue import table_direction',
         f'''from wrist_cue import table_direction
from b1_wrist_handover import WristHandover, conflicting_edge, observation_target


HANDOVER_SHA256 = "{digest(data)}"'''),
        ('        self.approaching = False\n        self.reset_approach()',
         '''        self.approaching = False
        handover = Path(__file__).with_name("b1_wrist_handover.json").read_bytes()
        if hashlib.sha256(handover).hexdigest() != HANDOVER_SHA256:
            raise ValueError("B1 腕部观察位校验失败")
        self.handover_refs = json.loads(handover)
        self.reset_approach()'''),
        ('        self.motion = ApproachMotion()', '        self.motion = ApproachMotion()\n        self.handover = WristHandover(self.handover_refs)'),
        ('        overhead = np.r_[uv, 1.0] @ self.table_map - xyz[:2] if uv is not None else None',
         '        block = np.r_[uv, 1.0] @ self.table_map if uv is not None else None\n'
         '        overhead = block - xyz[:2] if block is not None else None'),
        ('        target, stage = self.motion.predict(goal, q, previous, dt, overhead, flange, tool)',
         '''        observation_z, handover_status = self.handover.observe(
            stamp, xyz=xyz, up=transform[2, :3], opening=q[6], block=block,
            face=height.get("observed_face"), supported=height.get("observation_support"),
            wrist_ok=height.get("wrist_ok", False),
        )
        if observation_z is not None:
            target, moved = observation_target(q, previous, dt, observation_z, flange, tool)
            stage = "observe_wrist" if moved else "hold_observation_lead"
            self.motion.locked_z = float(tcp(target, flange, tool)[0][2])
            self.motion.waiting_for_wrist = True
        else:
            if wrist_xy is None and conflicting_edge(edge, overhead):
                goal = Approach("hold_view_conflict", np.zeros(3))
            elif self.handover.observing and goal.phase == "align_overhead":
                goal = Approach("hold_wrist", np.zeros(3))
            target, stage = self.motion.predict(goal, q, previous, dt, overhead, flange, tool)'''),
        ('wrist_source=height.get("wrist_source"), geometric_ready=goal.ready)',
         '''wrist_source=height.get("wrist_source"), geometric_ready=goal.ready,
                          wrist_handover=handover_status, observation_floor_mm=observation_z)'''),
    )
    parts["b1_coupled_live.py"] = replace(parts["b1_coupled_live.py"].decode(), edits).encode()
    target.mkdir(parents=True, exist_ok=True)
    for name, item in parts.items():
        if name.endswith(".py"):
            compile(item, name, "exec")
        (target / name).write_bytes(item)
    return dict(hashes={name: digest(item) for name, item in parts.items()},
                calibration_episodes=len(table["contact_xy_z"]), source_features_sha256=digest(features))


if __name__ == "__main__":
    print(json.dumps(build(*map(Path, sys.argv[1:])), indent=2))
