"""Build a pinned B1 inference adapter and the station's private calibration."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
OFFLINE = HERE.parent / "piper_b1_coupled_approach_20261201"
DEPLOYED = HERE.parent / "piper_b1_pika_full_trace_deploy_20261201"
PROFILE = "27fca3b2b3252827076d08aff0a122e3ec12004e07959ce7992c0b74e0b3d88d"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def replace(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Cannot locate one exact integration point: {before}")
    return text.replace(before, after, 1)


def calibration(base, baseline):
    field = read(base / "b1_coupled_field_private.json")
    evidence = read(OFFLINE / "evidence.json")
    features_path = base / "b1_shared_height_features_private.json"
    map_path = base / "b1_vision_contrasts/final.json"
    assert sha(features_path.read_bytes()) == evidence["source_hashes"]["features"]
    assert sha((base / "b1_coupled_field_private.json").read_bytes()) == evidence["source_hashes"]["field"]
    assert sha(map_path.read_bytes()) == field["map_sha256"]
    relative = base / "b1_height_preview_1201/payload/b1_height_relative.py"
    assert sha(relative.read_bytes()) == baseline["b1_height_relative.py"]
    spec = importlib.util.spec_from_file_location("b1_frozen_relative", relative)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    datasets = read(features_path)
    examples = datasets["calibration"]["regression"]
    assert not examples.keys() & datasets["replay"]["regression"].keys()
    records = [(name, row, np.asarray(episode["contact_xyz"])[:2]-row["xyz"][:2])
               for name, episode in examples.items() for row in episode["rows"] if row["pixels"] is not None]
    ids = np.array([name for name, _, _ in records])
    x = np.array([model.features(row, "fused")[0] for _, row, _ in records])
    y = np.array([point for _, _, point in records])
    assert len(set(ids)) == 48 and len(records) == 1416
    fits = [model.fit(x, y[:, axis], ids, 5.0) for axis in range(2)]
    config = dict(profile_sha256=PROFILE, overhead_matrix=read(map_path)["geometry"]["table_map"], xy_fits=fits)
    return (json.dumps(config, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def patch_observer(source):
    source = replace(source, "def update(self, stamp, image, q, transform, xyz, visual, prepared):",
                     "def update(self, stamp, image, q, transform, xyz, visual, prepared, *, include_geometry=False):")
    source = replace(source, "        return dict(stamp=stamp, relative_height_mm=height,",
                     "        result = dict(stamp=stamp, relative_height_mm=height,")
    return replace(source, '                    reason=reason, aligned=reason == "eligible", calibration_id=self.calibration_id)',
                   '''                    reason=reason, aligned=reason == "eligible", calibration_id=self.calibration_id)
        if include_geometry:
            result["geometry"] = row
        return result''')


def patch_runner(source, calibration_digest):
    source = replace(source, 'B1_WRIST_GRIP = "B1-ode50-wrist-20261127"',
        f'B1_WRIST_GRIP = "B1-ode50-wrist-20261127"\nB1_COUPLED_CALIBRATION = "{calibration_digest}"')
    source = replace(source, "        infer_loop(link,cameras,model,archive,fixed_grip,height_observer,height_workers)",
        """        if task == B1_WRIST_GRIP and not height_only:
            from concurrent.futures import ThreadPoolExecutor
            from b1_coupled_live import CoupledPredictor
            workers = clean.enter_context(ThreadPoolExecutor(max_workers=2))
            coupled = CoupledPredictor(model, PROFILES[task]['sha256'], B1_COUPLED_CALIBRATION, workers)
            model.predict_recorded = coupled.predict_recorded
        infer_loop(link,cameras,model,archive,fixed_grip,height_observer,height_workers)""")
    source = replace(source, '        header["policy"]=profile',
        '''        if task == B1_WRIST_GRIP and not height_only:
            header["b1_coupled_approach"] = dict(calibration_sha256=B1_COUPLED_CALIBRATION, confirm_frames=3)
        header["policy"]=profile''')
    return replace(source, '                                display["channels"] += f"　B1 门控 35/60 mm · {detail}"',
        '''                                display["channels"] += f"　B1 门控 35/60 mm · {detail}"
                                coupled = msg.get("grasp_alignment", {}).get("coupled_approach")
                                if coupled:
                                    phase = coupled["phase"]
                                    stage = ("连续确认" if phase == "ready" else "相对高度下探" if phase == "descend"
                                             else "横向纠偏" if phase.startswith("align_") else "等待腕部证据")
                                    display["channels"] += "　B1 对准后下探 · " + stage''')


def patch_approach(source):
    source = replace(source, "def joint_horizon(q, displacement, flange, tool):",
                     "def joint_horizon(q, displacement, flange, tool, *, steps=8):")
    return replace(source, "    knots = start + np.arange(1, 9)[:, None] * np.asarray(displacement) / 8\n"
                           "    targets = np.repeat(q[None, :], 8, axis=0)",
                   "    knots = start + np.arange(1, steps + 1)[:, None] * np.asarray(displacement) / 8\n"
                   "    targets = np.repeat(q[None, :], steps, axis=0)")


def build(base, output):
    known = read(DEPLOYED / "evidence.json")
    baseline = known["unchanged"] | known["changed_files"]
    runner = base / "b1_pika_full_trace_installed_1201/runner.py"
    observer = base / "b1_height_preview_1201/payload/b1_height_preview.py"
    assert sha(runner.read_bytes()) == baseline[runner.name] and sha(observer.read_bytes()) == baseline[observer.name]
    config = calibration(base, baseline)
    payload = {"b1_coupled_calibration.json": config,
               "b1_coupled_approach.py": patch_approach((OFFLINE / "approach.py").read_text(encoding="utf-8")).encode(),
               "b1_coupled_live.py": (HERE / "b1_coupled_live.py").read_bytes(),
               runner.name: patch_runner(runner.read_text(encoding="utf-8"), sha(config)).encode(),
               observer.name: patch_observer(observer.read_text(encoding="utf-8")).encode()}
    output.mkdir(parents=True, exist_ok=True)
    for name, data in payload.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
        (output / name).write_bytes(data)
    return dict(after={name: sha(data) for name, data in payload.items()},
                before=baseline | {name: None for name in payload if name not in baseline})


if __name__ == "__main__":
    result = build(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(result, indent=2))
