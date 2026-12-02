"""Compare bounded Cartesian correction on archived poses, including reduced steps."""
import json
from pathlib import Path
import numpy as np
import torch
from relative_policy import joint_plan
from relative_station_ik import solve
from spatial_policy import DH


def main():
    torch.set_num_threads(1)
    stage = Path(__file__).resolve().parent
    key = 'B1-ode74-relative-20261202'
    profile = json.loads((stage / 'profiles.json').read_bytes())[key]
    poses = np.load(stage.parent / profile['dataset'] / 'state.npy', mmap_mode='r')
    tip = np.asarray(profile['alignment']['spatial_envelope']['flange_tip_mm'], dtype=np.float32)
    directions = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]], dtype=np.float32)
    offsets = np.concatenate([directions * r for r in (1., 5., 15., 30.)])
    frames = np.linspace(0, len(poses) - 1, 16, dtype=int)
    base = np.repeat(np.array(poses[frames], dtype=np.float32), len(offsets), axis=0)
    shifts = np.tile(offsets, (len(frames), 1))
    actual, scales = solve(base, shifts, tip.astype(float), DH)
    with torch.inference_mode():
        reference, fractions = joint_plan(torch.tensor(base)[None], torch.tensor(shifts)[None], torch.tensor(tip))
    want = reference[0].numpy()
    assert np.array_equal(scales, fractions[0].numpy()) and np.array_equal(want[:, 6], actual[:, 6])
    assert (scales < 1).any() and (scales == 1).any()
    delta_deg = float(np.degrees(np.abs(want[:, :6] - actual[:, :6])).max())
    assert delta_deg <= .001
    values, counts = np.unique(scales, return_counts=True)
    report = dict(targets=len(base), max_joint_error_deg=delta_deg, gripper_equal=True,
                  fractions_equal=True, counts={str(q): int(n) for q, n in zip(values, counts)})
    print(json.dumps(report))
    (stage / 'ik_check.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
