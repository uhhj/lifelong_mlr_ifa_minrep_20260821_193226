"""Extract calibration and replay measurements from recorded files only."""

import ast
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def functions(path, names):
    source = ast.parse(path.read_text(encoding="utf8"))
    definitions = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in definitions} == set(names)
    namespace = dict(cv2=cv2, np=np)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), path.name, "exec"), namespace)
    return [namespace[name] for name in names]


def measurements(image, box, fingertip):
    if box is None:
        return None
    x, y, w, h = map(float, box)
    if w < 35 or h < 10:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    chroma = np.ptp(image, axis=2)
    left = fingertip(gray, chroma, 0, min(307, round(x - 8)), "left")
    right = fingertip(gray, chroma, max(396, round(x + w + 8)), 640, "right")
    return [x, y, w, h, left, right]


def state(ip, model, rec, labels):
    rows = rec["rows"]
    valid = np.array([ip.rp.valid(r) for r in rows])
    feedback = np.array([ip.rp.at(r, "feedback") if ok else np.zeros(7) for r, ok in zip(rows, valid)])
    command = [ip.rp.at(r, "target")[6] if ok else np.nan for r, ok in zip(rows, valid)]
    stamps = np.array([r["sample_monotonic_ns"] for r in rows], dtype=np.int64)
    transforms = model.aligner.flange(np.rad2deg(feedback[:, :6]))
    rotation = transforms[:, :3, :3]
    xyz = transforms[:, :3, 3] + rotation @ model.aligner.par["tip"]
    _, marks = labels(command, stamps)
    close = marks["close"]
    contact = None
    if close is not None:
        closed = valid & (feedback[:, 6] <= 49)
        indices = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(closed, 3).all(1))
        indices = indices[(indices >= close) & (indices <= close + 45)]
        if len(indices):
            contact = int(indices[0])
    return valid, stamps, feedback, rotation, xyz, close, contact


def extract_episode(ip, rec, data, vision, selected, eligible):
    from b1_alignment_gate import wrist_block, wrist_centered
    from wrist_memory import WristMemory, compatible

    valid, stamps, feedback, rotation, xyz, _, _ = data
    edge, supported, visible, fingertip = vision
    memory = WristMemory(edge, supported, visible, wrist_centered)
    observations = []
    for i in sorted(set(j for idx in selected for j in range(max(0, idx - 5), idx + 1))):
        if not valid[i]:
            continue
        image = ip.rp.imaging(rec, i, "wrist")
        stock = wrist_block(image)
        direct = wrist_centered(stock, feedback[i, 6])
        support, _, face, box = memory.update(int(stamps[i]), image, float(feedback[i, 6]), stock, eligible(i))
        if i not in selected:
            continue
        source = "direct" if direct else "supplement" if support else None
        direct_edges = supported(edge(image), stock) if direct else None
        if direct:
            box = direct_edges if direct_edges is not None else face if face is not None and compatible(face, stock) else stock
        if not source:
            box = None
        observations.append(dict(frame=i, stamp=int(stamps[i]), xyz=xyz[i].tolist(), up=rotation[i, 2].tolist(),
                                 source=source, pixels=measurements(image, box, fingertip)))
    return observations


def main():
    # Existing parity/record readers use the first seven command-line arguments.
    work, _, _, edge, tracked, _, parity = map(Path, sys.argv[1:8])
    diag = work / "offline_diagnostics"
    gripper = diag / "b1_binary_gripper_20261129"
    memory = diag / "b1_wrist_short_memory_20261129"
    descent = diag / "b1_wrist_descent_20261129"
    sys.path[:0] = [str(parity), str(gripper), str(memory)]
    import inputs as ip
    from basis import rows
    from train import labels

    _, model, _ = ip.init()
    wrist_fns = functions(tracked / "wrist_lines.py", ("segments", "face_candidates", "outline_candidates", "visible_face"))
    edge_fns = functions(edge / "temporal.py", ("edge_data", "supported_box"))
    fingertip = functions(descent / "motion_clips.py", ("fingertip",))[0]
    vision = (*edge_fns, wrist_fns[-1], fingertip)
    trace_path = memory / "frame_private.json"
    trace = read(trace_path)
    ranking = read(ip.root / "selection.json")["ranking"]
    train_labels = read(gripper / "training.json")["labels"]
    newer = ((r["id"], ip.rp.load_record(work / "batches/B1_20261123" / r["source"], r["first"]))
             for r in ranking if r["id"] in train_labels)
    evidence = dict(calibration={}, replay={}, identity={
        f.name: sha(f) for f in (trace_path, edge / "temporal.py", tracked / "wrist_lines.py",
                                 descent / "motion_clips.py", ip.live / "b1_alignment_gate.py",
                                 ip.live / "b1_placement.py", ip.live / "runner.py")})
    mode = sys.argv[8]
    for group, calibration in (("archive", rows("train")), ("regression", newer)):
        if mode in ("all", "calibration"):
            fitted = evidence["calibration"][group] = {}
            for episode, rec in calibration:
                assert episode not in trace[group]
                data = state(ip, model, rec, labels)
                valid, _, fb, _, xyz, close, contact = data
                if contact is None:
                    continue
                distance = np.linalg.norm(xyz[:, :2] - xyz[contact, :2], axis=1)
                dz = xyz[:, 2] - xyz[contact, 2]
                keep = set(int(i) for i in range(max(0, close - 45), contact)
                           if valid[i] and fb[i, 6] > 49 and distance[i] < 38 and -12 < dz[i] < 55)
                out = extract_episode(ip, rec, data, vision, keep, lambda _: True)
                fitted[episode] = dict(close=close, contact_xyz=xyz[contact].tolist(), rows=out)
        if mode in ("all", "replay"):
            held = evidence["replay"][group] = {}
            for episode, rec in ip.subjects(group):
                data = state(ip, model, rec, labels)
                valid, stamps, _, _, xyz, _, _ = data
                allowed = {r["frame"]: r for r in trace[group][episode]}
                assert all(valid[i] and r["stamp"] == stamps[i] and abs(xyz[i, 2] - r["z_mm"]) < 1e-5
                           for i, r in allowed.items())
                keep = {i for i, r in allowed.items() if r["new_over"]}
                out = extract_episode(ip, rec, data, vision, keep,
                                      lambda i: bool(allowed.get(i, {}).get("new_over")))
                held[episode] = out
    print(json.dumps(evidence, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
