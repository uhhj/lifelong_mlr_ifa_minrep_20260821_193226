"""Assemble a B1 preview payload. Calibration coefficients stay in the private build."""

import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

from patch_existing import build


HERE = Path(__file__).resolve().parent
PROFILE = "B1-ode50-wrist-20261127"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(source, names):
    text = source.read_text(encoding="utf8")
    nodes = {n.name: n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
    return "\n\n".join(ast.get_source_segment(text, nodes[name]) for name in names)


def assemble(root, target):
    target.mkdir(parents=True, exist_ok=True)
    previous = HERE.parent / "piper_b1_shared_grasp_height_20261130"
    prior = read(previous / "outcomes.json")
    sys.path.insert(0, str(previous))
    from replay import calibrate

    source = root / "b1_shared_height_merged_private.json"
    assert sha(source) == prior["inputs"]["measurements"]
    frozen = read(source)
    moving, wrist, receipt = calibrate(frozen["calibration"]["regression"])
    assert receipt == prior["results"]["regression"]["calibration"]
    snapshot = root / "gate1127/round_1128/station"
    remote = read(root / "height_preview_inventory_private.json")["hashes"]
    for name in ("runner.py", "desktop.py", "profiles.json"):
        assert sha(snapshot / name) == remote[name]
    profile = read(snapshot / "profiles.json")[PROFILE]
    prior_pause = read(root / "b1_wrist_resume_descent/outcomes.json")
    cal = read(root / "b1_close_height/calibration.json")["fit_counts"]["regression"]
    calibration = dict(profile_sha256=profile["sha256"], batch="20261123", moving=moving, wrist=wrist,
                       post_pause_settings=prior_pause["settings"], post_pause_height_band_mm=[cal["min_mm"], cal["max_mm"]],
                       supplement_edge_max=prior["settings"]["supplement_edge_max"])
    calibration["calibration_id"] = hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()
    (target / "b1_height_calibration.json").write_text(json.dumps(calibration, indent=2) + "\n",
                                                        encoding="utf8", newline="\n")
    sources = (
        (root / "gate1127/edge_1128/temporal.py", ("edge_data", "supported_box")),
        (root / "gate1127/occlusion_final_1128/wrist_lines.py", ("segments", "face_candidates", "outline_candidates", "visible_face")),
        (root / "b1_wrist_descent/motion_clips.py", ("fingertip",)),
        (previous / "extract.py", ("measurements",)),
    )
    for path, _ in sources[:-1]:
        assert sha(path) == frozen["identity"][path.name]
    vision = '"""Current-frame wrist features from the frozen B1 replay functions."""\n\nimport cv2\nimport numpy as np\n\n'
    vision += "\n\n".join(extract(path, names) for path, names in sources) + "\n"
    (target / "b1_height_vision.py").write_text(vision, encoding="utf8", newline="\n")
    copies = {
        "b1_height_preview.py": HERE / "b1_height_preview.py",
        "b1_height_relative.py": previous / "relative_height.py",
        "b1_height_memory.py": HERE.parent / "piper_b1_wrist_short_memory_20261129/wrist_memory.py",
        "b1_height_descent.py": HERE.parent / "piper_b1_wrist_resume_descent_20261129/descent_after_pause.py",
    }
    for name, path in copies.items():
        shutil.copyfile(path, target / name)
    build(snapshot, target)
    for path in target.glob("*.py"):
        compile(path.read_bytes(), path.name, "exec")
    print(json.dumps(dict(calibration_id=calibration["calibration_id"],
                          files={p.name: sha(p) for p in sorted(target.iterdir()) if p.is_file()}), indent=2))


if __name__ == "__main__":
    assemble(Path(sys.argv[1]), Path(sys.argv[2]))
