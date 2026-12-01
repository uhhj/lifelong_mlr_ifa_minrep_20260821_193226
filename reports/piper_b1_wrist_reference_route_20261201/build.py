"""Build the B1 reference-view route from the verified offline handover revision."""

import base64
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent


def read(p):
    return json.loads(p.read_bytes())


def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()


def read_gzip_record(path):
    wrap = read(path)
    raw = gzip.decompress(base64.b64decode(wrap["gzip_base64"], validate=True))
    assert hash_bytes(raw) == wrap["sha256"]
    return json.loads(raw), wrap["sha256"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def update(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected B1 integration point: {old}")
    return text.replace(old, new)


def calibration(root, stage):
    previous = read(REPORTS/"piper_b1_wrist_handover_20261201/evidence.json")
    raw = (root/"b1_shared_height_features_private.json").read_bytes()
    assert hash_bytes(raw) == previous["source_features_sha256"]
    features = json.loads(raw)
    inputs, source_sha = read_gzip_record(root/"b1_wrist_reference_inputs_private.json")
    kinematics = root/"repeat_alignment_review/fit_gripper.py"
    prior = read(REPORTS/"piper_b1_approach_field_20261201/evidence.json")
    assert hash_bytes(kinematics.read_bytes()) == prior["kinematics_sha256"]
    flange = load(kinematics,"verified_reference_fk").flange
    relative = load(root/"b1_height_preview_1201/payload/b1_height_relative.py", "verified_reference_height")
    anchor = read(root/"b1_coupled_field_private.json")["rows"][0]
    mat = flange(np.degrees(anchor["q"][:6]))
    tool = mat[:3,:3].T@(anchor["xyz"]-mat[:3,3])
    hc = read(stage/"b1_height_calibration.json")
    xy = read(stage/"b1_coupled_calibration.json")["xy_fits"]
    source = {k:v for group in features["calibration"].values() for k,v in group.items()}
    assert not any(set(source) & set(group) for group in features["replay"].values())
    floor = max(v["contact_xyz"][2] for v in source.values()) + 24.0
    references = []
    for ep, rec in source.items():
        snapshots = inputs["calibration_feedback"].get(ep, {}).get("q", {})
        estimator = relative.RelativeHeight(hc["moving"], hc["wrist"])
        eligible = []
        for frame in rec["rows"]:
            height, wrist, _, _ = estimator.update(frame["stamp"], frame)
            q = snapshots.get(str(frame["stamp"]))
            if q is None or frame["pixels"] is None:
                continue
            xyz = np.asarray(frame["xyz"])
            t = flange(np.degrees(q))
            assert np.linalg.norm(xyz-(t[:3,3]+t[:3,:3]@tool)) < 1e-5
            if not floor <= xyz[2] <= 55 or np.linalg.norm(xyz[:2]-rec["contact_xyz"][:2]) > 13:
                continue
            if height is None or wrist is None or height <= 12 or abs(height-wrist) > 5:
                continue
            f, _ = relative.features(frame,"fused")
            gap = np.linalg.norm([relative.vector(item,np.asarray(f)) for item in xy])
            if gap > 8:
                continue
            eligible.append(dict(q=q, xyz=xyz.tolist(), contact=rec["contact_xyz"], gap=float(gap)))
        if eligible:
            references.append(min(eligible, key=lambda item: abs(item["xyz"][2]-37)+item["gap"]/3))
    return dict(approach_floor_mm=floor, references=references), source_sha


def build(root, stage):
    parent = load(REPORTS/"piper_b1_wrist_handover_20261201/build.py", "previous_wrist_candidate")
    old = parent.build(root, stage)
    documented = read(REPORTS/"piper_b1_wrist_handover_20261201/evidence.json")
    assert old["hashes"] == documented["hashes"]
    config, source_sha = calibration(root, stage)
    data = json.dumps(config,separators=(",",":"),allow_nan=False).encode()
    (stage/"b1_wrist_reference.json").write_bytes(data)
    (stage/"b1_wrist_reference.py").write_bytes((HERE/"b1_wrist_reference.py").read_bytes())
    path = stage/"b1_coupled_live.py"
    text = path.read_text(encoding="utf8")
    text = update(text,"from b1_wrist_handover import WristHandover, conflicting_edge, observation_target",
        "from b1_wrist_handover import WristHandover, conflicting_edge, observation_target\n"
        "from b1_wrist_reference import WristReference, visible_wood")
    text = update(text,"        self.handover_refs = json.loads(handover)",
        f'''        self.handover_refs = json.loads(handover)
        reference = Path(__file__).with_name("b1_wrist_reference.json").read_bytes()
        if hashlib.sha256(reference).hexdigest() != "{hash_bytes(data)}":
            raise ValueError("B1 示范观察位校验失败")
        self.references = json.loads(reference)''')
    text = update(text,"        self.handover = WristHandover(self.handover_refs)",
        "        self.handover = WristHandover(self.handover_refs)\n        self.reference = WristReference(self.references)")
    text = update(text,"        if observation_z is not None:\n            target, moved = observation_target",
        '''        native = bool(self.reference.goal is None and not self.reference.completed and
                      distance is not None and 12 <= distance <= 48 and xyz[2] > self.reference.floor+10 and
                      visible_wood(pixels[0], np.asarray(uv)) is not None)
        usable_wrist = (goal.phase in ("descend", "ready") or (goal.phase == "align_wrist" and
                       self.reference.goal is not None and
                       np.max(abs(self.reference.goal[:6]-q[:6])) <= np.deg2rad(1.0)))
        reference, reference_status = self.reference.observe(stamp, block, native, q, previous, flange, tool, usable_wrist)
        if reference is not None:
            goal = Approach("hold_wrist", np.zeros(3))
            if reference_status == "hold_reference_conflict":
                target, stage = np.asarray(previous), reference_status
            else:
                target, stage = self.reference.step(q, previous, dt, flange, tool)
            self.motion.locked_z = float(tcp(target, flange, tool)[0][2])
            self.motion.waiting_for_wrist = True
        elif observation_z is not None:
            target, moved = observation_target''')
    text = update(text,"wrist_handover=handover_status, observation_floor_mm=observation_z)",
        "wrist_handover=handover_status, observation_floor_mm=observation_z, reference_status=reference_status)")
    path.write_bytes(text.encode())
    runner = stage/"runner.py"
    source = runner.read_text(encoding="utf8")
    changed = update(source,"motion='fixed-z-bridge-v2'","motion='wrist-reference-v1'")
    changed = update(changed,'        self.first_hold = False\n\n    def finish_policy',
        '''        self.first_hold = False
        self.reference_moved = False
        self.handoff_deadline_ns = None

    def wrist_handoff_deadline(self, msg, target, now):
        if not self.stop_at_end or self.profile['sha256'] != WRIST_BUNDLE or self.handoff_deadline_ns is not None:
            return
        plan = msg.get("grasp_alignment", {}).get("coupled_approach", {})
        if plan.get("phase") == "wrist_reference" and target[:6] != self.previous[:6]:
            self.reference_moved = True
        if (self.reference_moved and plan.get("reference_status") == "use_wrist"
                and plan.get("phase") in ("descend", "ready") and plan.get("wrist_xy_mm") is not None
                and plan.get("relative_height_mm") is not None
                and self.placement.phase in ("approach", "closing")):
            budget = int(self.profile['duration']*NS)
            self.handoff_deadline_ns = min(self.started+2*budget, now+budget)
            self.log(dict(event="b1_wrist_handoff_deadline", mono_ns=now, deadline_ns=self.handoff_deadline_ns,
                          absolute_limit_ns=self.started+2*budget))

    def finish_policy''')
    changed = update(changed,"        if now-self.started>=limit*NS:\n",
        '''        deadline = self.handoff_deadline_ns or self.started+int(limit*NS)
        if now >= deadline:
            limit = (deadline-self.started)/NS
''')
    changed = update(changed,'            self.previous=target\n            self.last_dispatch_stamp=stamp',
        '            self.wrist_handoff_deadline(msg, target, now)\n'
        '            self.previous=target\n            self.last_dispatch_stamp=stamp')
    changed = update(changed,'else "横向纠偏" if phase.startswith("align_") else "等待腕部证据")',
        'else "前往示范观察位" if phase.startswith("wrist_reference")\n'
        '                                             else "横向纠偏" if phase.startswith("align_") else "等待腕部证据")')
    runner.write_bytes(changed.encode())
    for p in stage.glob("*.py"):
        compile(p.read_bytes(),p.name,"exec")
    return dict(hashes={p.name:hash_bytes(p.read_bytes()) for p in sorted(stage.iterdir()) if p.is_file()},
                reference_episodes=len(config["references"]), source_feedback_sha256=source_sha)


if __name__ == "__main__":
    print(json.dumps(build(*map(Path,sys.argv[1:])),indent=2))
