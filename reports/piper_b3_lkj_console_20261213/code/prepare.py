from pathlib import Path
import json
import hashlib
import os
import shutil

def patch(source):
    pairs = [
        ("def load_policy(profile):", """def load_policy(profile):
    if profile.get('predictor') == 'b3_state5':
        from b3_state5_policy import DrawerPredictor
        return DrawerPredictor(profile)"""),
        ('        send(link,dict(op="query",stamp=stamp))', '''        request = dict(op="query", stamp=stamp)
        if i1_native and getattr(model, "needs_window_feedback", False):
            from i1_schedule import stamp_of
            request["window_stamps"] = [stamp_of(item) for item in window]
        send(link, request)'''),
        ('                        if session.aligned_b1:\n                            query["gripper_phase"]', '''                        if q is not None and profile.get("predictor") == "b3_state5":
                            samples = [state.observation_sample(t) for t in msg["window_stamps"][:-1]]
                            query["state_rows"] = [s[0] for s in samples] + [q]
                            query["state_feedback_ns"] = [s[1] for s in samples] + [feedback_ns]
                        if session.aligned_b1:
                            query["gripper_phase"]'''),
    ]
    for old, new in pairs:
        assert source.count(old) == 1
        source = source.replace(old, new)
    return source


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(station, stage, dest):
    base = station.parent.parent / "offline_diagnostics"
    root = base / "b3_drawer_state5_20261213"
    old = base / "b3_drawer_state4_20261209"
    eef = base / "i1_train50_ode_eef_abcd_20261208/code"
    v3 = base / "i1_ode_v3_bc_20261207/code"
    stage.mkdir(exist_ok=True)
    backup = dest / "before"
    backup.mkdir(exist_ok=True)
    for item in station.iterdir():
        if item.name not in ("__pycache__", "catalog.py", "b3_state5_policy.py", "runner.py", "profiles.json"):
            if not (stage / item.name).exists():
                (stage / item.name).symlink_to(item, target_is_directory=item.is_dir())
    for name in ("runner.py", "profiles.json", "catalog.py"):
        if not (backup / name).exists():
            shutil.copy2(station / name, backup / name)
        assert digest(station / name) == digest(backup / name)
    # Stage needs its own catalog because HERE is derived from its resolved filename.
    if (stage / "catalog.py").is_symlink():
        (stage / "catalog.py").unlink()
    shutil.copy2(station / "catalog.py", stage / "catalog.py")
    (stage / "runner.py").write_text(patch((station / "runner.py").read_text()))
    shutil.copy2(dest / "b3_state5_policy.py", stage / "b3_state5_policy.py")
    profiles = json.loads((station / "profiles.json").read_text())
    template = profiles["B3-Drawer-Noise05-20261210"]
    results = {}
    for group, epoch, name in [("L",15,"末端历史+腕图"),("K",15,"关节历史"),("J",35,"仅开度")]:
        label = f"{group}{epoch}"
        key = f"B3-Drawer-{label}-20261213"
        run = root / "variants" / group
        pre = json.loads((run / "preflight.json").read_bytes())["protocol"]
        ck = run / "weights" / f"ema_{epoch:03d}.pt"
        record = json.loads((root / f"postcheck/{group}_{epoch:03d}.json").read_bytes())
        assert (group, epoch, digest(ck)) == (record["group"], record["epoch"], record["weight"])
        assert pre["indices"]["metadata.json"] == template["metadata_sha256"] == digest(old / "cache/metadata.json")
        assert pre["intents"] == ["OPEN","CLOSE","HOLD","RELEASE"]
        assets = {root / "code/train5.py":pre["trainer"], root / "code/motion.py":pre["motion_code"],
                  root / "code/stages.py":pre["stage_code"], old / "code/b1train.py":pre["original_trainer"]}
        for filename, expected in pre["frozen"].items():
            path, = [folder / filename for folder in (v3,eef,old / "code")
                     if (folder / filename).is_file() and digest(folder / filename) == expected]
            assets[path] = expected
        assert all(digest(p) == h for p,h in assets.items())
        assert key not in profiles
        profiles[key] = dict(template, version=f"{label} · {name}", predictor="b3_state5",
             group=group, epoch=epoch, updates=321*epoch, representation="relative_tool_intent",
             checkpoint=os.path.relpath(ck, station.parent), sha256=record["weight"],
             observation_mode=pre["observation_mode"], vision=pre["vision"],
             inference_sources={os.path.relpath(p,root):h for p,h in assets.items()},
             gripper_transport="pika_usb17", gripper_close_mm=30, gripper_open_mm=70,
             jaw_intents=pre["intents"])
        assert not profiles[key].get("gripper_close_below_feedback") and "start_range" not in profiles[key]
        results[label] = dict(key=key,sha256=record["weight"],dimension=pre["observation_contract"]["width"],
                              updates=epoch*321, mode=pre["observation_mode"], vision=pre["vision"])
    (stage / "profiles.json").write_text(json.dumps(profiles, ensure_ascii=False,indent=2)+"\n")
    return results
