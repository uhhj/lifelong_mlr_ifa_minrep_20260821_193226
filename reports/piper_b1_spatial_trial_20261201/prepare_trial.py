"""Add a separately numbered weight choice to a staging copy of the console."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from catalog import digest
from spatial_trial_guard import GEOMETRY, read_flange


KEY = 'B1-ode50-spatial-20261201'
BASE = 'B1-ode50-wrist-20261127'
WEIGHT = '7b66bb3696a5e4983260f3e1d7ccf0c85a0336f1d60878620c6c68ccc15e5825'


def patch_runner(source, bundle):
    edits = (
        ("        if profile['sha256'] == WRIST_BUNDLE:\n",
         "        if profile['sha256'] == SPATIAL_BUNDLE:\n"
         "            from spatial_ode_trial import SpatialTrial\n"
         "            return SpatialTrial(profile)\n"
         "        if profile['sha256'] == WRIST_BUNDLE:\n"),
        ("FIXED_B1_PROFILES = {B1_FIXED_GRIP: BUNDLE, B1_WRIST_GRIP: WRIST_BUNDLE}",
         f"B1_SPATIAL_GRIP = {KEY!r}\nSPATIAL_BUNDLE = {bundle!r}\n"
         "FIXED_B1_PROFILES = {B1_FIXED_GRIP: BUNDLE, B1_WRIST_GRIP: WRIST_BUNDLE, B1_SPATIAL_GRIP: SPATIAL_BUNDLE}"),
        ("        self.gripper = None\n", "        self.gripper = None\n"
         "        self.spatial_height_limit = None\n"
         "        if profile and profile.get('sha256') == SPATIAL_BUNDLE:\n"
         "            from spatial_trial_guard import HeightLimit\n"
         "            self.spatial_height_limit = HeightLimit(profile)\n"),
        ("    with ExitStack() as clean:\n        conf=configured_cameras()\n",
         "    with ExitStack() as clean:\n"
         "        if task == B1_SPATIAL_GRIP:\n"
         "            clean.callback(model.close)\n"
         "        conf=configured_cameras()\n"),
        ("            receipts = ArmTargetReceipt(trace, stamp, target) if trace is not None else []\n",
         "            receipts = ArmTargetReceipt(trace, stamp, target) if trace is not None else []\n"
         "            if self.spatial_height_limit is not None:\n"
         "                row['spatial_target_height_mm'] = self.spatial_height_limit.check(target)\n"),
        ("show_b1_start_pose = task == B1_WRIST_GRIP and not height_only",
         "show_b1_start_pose = task in (B1_WRIST_GRIP, B1_SPATIAL_GRIP) and not height_only"),
    )
    for old, new in edits:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


def prepare(stage, live, checkpoint):
    work = live.parent
    assert stage.parent == work and stage != live
    assert digest(checkpoint) == WEIGHT
    inventory = json.loads((live / 'profiles.json').read_bytes())
    assert KEY not in inventory
    original = inventory[BASE]
    alignment = json.loads(json.dumps(original['alignment']))
    alignment['base_sha256'] = WEIGHT
    alignment['spatial_code_sha256'] = digest(stage / 'spatial_policy.py')
    alignment['station_files'].update({n: digest(stage / n) for n in ('spatial_ode_trial.py', 'spatial_trial_guard.py')})
    tip = json.loads((checkpoint.parents[1] / 'coverage.json').read_bytes())['flange_tip_mm']
    dataset = work / original['dataset']
    feedback = np.load(dataset / 'state.npy', mmap_mode='r')
    metadata = json.loads((dataset / 'metadata.json').read_bytes())
    assert feedback.shape == (9731, 7) and metadata['manifest_sha256'] == original['manifest']
    geometry = digest(work / GEOMETRY)
    flange = read_flange(work, geometry)
    poses = flange(np.rad2deg(feedback[:, :6].astype(np.float64)))
    heights = poses[:, 2, 3] + poses[:, 2, :3] @ tip
    assert np.isfinite(heights).all()
    floor = float(heights.min())
    alignment['spatial_envelope'] = dict(minimum_tcp_z_mm=floor, flange_tip_mm=tip, geometry_sha256=geometry)
    encoded = json.dumps(alignment, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    bundle = hashlib.sha256(encoded).hexdigest()
    inventory[KEY] = dict(original, version='12-01 空间视觉 EMA50（离线对照版）', alignment=alignment,
                          sha256=bundle, checkpoint=str(checkpoint.relative_to(work)),
                          adapter=str((live / 'spatial_ode_trial.py').relative_to(work)))
    # The staging runner resolves the adapter from the staging directory, too.
    validation = dict(inventory[KEY], adapter=str((stage / 'spatial_ode_trial.py').relative_to(work)))
    assert inventory[KEY]['end_mode'] == 'stop'
    (stage / 'profiles.json').write_text(json.dumps({**inventory, KEY: validation}, indent=2, ensure_ascii=False) + '\n')
    (stage / 'profiles.install.json').write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + '\n')
    patched = patch_runner((live / 'runner.py').read_text(), bundle)
    compile(patched, str(stage / 'runner.py'), 'exec')
    (stage / 'runner.py').write_text(patched)
    print(json.dumps(dict(profile=KEY, bundle_sha256=bundle, weight_sha256=WEIGHT, floor_mm=floor,
                          profiles_hash=digest(live/'profiles.json'), runner_hash=digest(live/'runner.py'))), flush=True)


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
