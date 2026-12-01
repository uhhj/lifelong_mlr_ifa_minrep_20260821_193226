"""Assemble an offline revision from the verified B1 deployment."""

import ast
import hashlib
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Unexpected B1 integration point: {old}")
    return text.replace(old, new)


def runner(text):
    changes = (
        ("def next_pair(cameras, previous):", "def next_pair(cameras, previous, *, bridge=None):"),
        ("              for cam,seq in zip(cameras,previous)]\n    for a in reversed(groups[0]):",
         """              for cam,seq in zip(cameras,previous)]
    if bridge is not None:
        from b1_pairing import select_pair
        return select_pair(groups, *bridge)
    for a in reversed(groups[0]):"""),
        ("    height_observer = None\n    if height_only:",
         "    coupled_route = task == B1_WRIST_GRIP and not height_only\n    height_observer = None\n    if height_only:"),
        ("        if task == B1_WRIST_GRIP and not height_only:\n            from concurrent.futures",
         "        if coupled_route:\n            from concurrent.futures"),
        ("        infer_loop(link,cameras,model,archive,fixed_grip,height_observer,height_workers)",
         "        infer_loop(link,cameras,model,archive,fixed_grip,height_observer,height_workers,bridge_pairs=coupled_route)"),
        ("def infer_loop(link,cameras,model,archive,fixed_grip=False,height_observer=None,height_workers=None):",
         "def infer_loop(link,cameras,model,archive,fixed_grip=False,height_observer=None,height_workers=None, *, bridge_pairs=False):"),
        ("        pair=next_pair(cameras,previous)",
         "        pair=next_pair(cameras,previous,bridge=(last,time.monotonic_ns()) if bridge_pairs else None)"),
        ("dict(calibration_sha256=B1_COUPLED_CALIBRATION, confirm_frames=3)",
         "dict(calibration_sha256=B1_COUPLED_CALIBRATION, confirm_frames=3, motion='fixed-z-bridge-v2')"),
    )
    for before, after in changes:
        text = replace(text, before, after)
    return text


def protected_logic(data):
    root = ast.parse(data)
    session = next(n for n in root.body if getattr(n,"name",None) == "Session")
    guard = next(n for n in root.body if getattr(n,"name",None) == "guard")
    stop = [ast.dump(line) for n in ast.walk(guard) if isinstance(n,ast.Try) for line in n.finalbody]
    clocks = [ast.dump(n) for n in root.body if isinstance(n,ast.Assign) and any(
        isinstance(t,ast.Name) and t.id in ("FRESH_NS", "SAFETY_NS") for t in n.targets)]
    return ast.dump(session), stop, clocks


def assemble(base, target):
    release = HERE.parent / "piper_b1_coupled_deploy_20261201/evidence.json"
    installed = json.loads(release.read_bytes())
    original = base / "b1_coupled_installed_1201"
    files = {name: (original/name).read_bytes() for name in installed["candidate"]}
    assert {name: sha(data) for name,data in files.items()} == installed["candidate"]
    calibration = base / "b1_height_preview_1201/payload/b1_height_calibration.json"
    files[calibration.name] = calibration.read_bytes()
    assert sha(files[calibration.name]) == installed["unchanged"][calibration.name]
    old = files["runner.py"]
    files["runner.py"] = runner(old.decode()).encode()
    assert protected_logic(old) == protected_logic(files["runner.py"])
    for name in ("b1_coupled_live.py", "b1_pairing.py", "b1_approach_motion.py"):
        files[name] = (HERE/name).read_bytes()
    target.mkdir(parents=True,exist_ok=True)
    for name,data in files.items():
        if name.endswith(".py"):
            compile(data,name,"exec")
        (target/name).write_bytes(data)
    return {name: sha(data) for name,data in files.items()}


if __name__ == "__main__":
    print(json.dumps(assemble(*map(Path, sys.argv[1:])), indent=2))
