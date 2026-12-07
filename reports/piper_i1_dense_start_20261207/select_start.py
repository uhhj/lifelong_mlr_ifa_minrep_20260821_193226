"""Select one observed I1 start with the tightest local six-joint neighborhood."""

import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np


def joint_slider_limits(source):
    tree = ast.parse(source.read_bytes(), filename=str(source))
    assignments = [node.value for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Attribute) and target.attr == 'joint_ranges'
                           for target in node.targets)]
    ranges, = map(ast.literal_eval, assignments)
    bounds_mrad = np.trunc(np.asarray(ranges) * 1000).astype(int)
    return np.rad2deg(bounds_mrad / 1000) * 1000


def select_start(cache, profiles_path, joint_window):
    metadata_bytes = (cache / 'metadata.json').read_bytes()
    metadata_hash = sha256(metadata_bytes).hexdigest()
    metadata = json.loads(metadata_bytes)
    profile = json.loads(profiles_path.read_bytes())['I1-ode50-clean-20261207']
    if metadata_hash != profile['metadata_sha256']:
        raise ValueError('The I1 training cache differs from the deployed profile')

    train = [episode for episode in metadata['episodes'] if episode['split'] == 'train']
    if len(train) != 61:
        raise ValueError('Unexpected number of I1 training demonstrations')
    state = np.load(cache / 'state.npy', mmap_mode='r', allow_pickle=False)
    starts = state[np.array([episode['start'] for episode in train])].astype(float)
    degrees = np.rad2deg(starts[:, :6])
    actual_ranges = np.column_stack((degrees.min(axis=0), degrees.max(axis=0)))
    if not np.isfinite(degrees).all() or not np.allclose(actual_ranges, profile['start_range'][:6], atol=.001):
        raise ValueError('I1 start observations do not reproduce the deployed start ranges')

    # Work at the same one-millidegree resolution as the joint controller.
    rows = np.rint(degrees * 1000).astype(int)
    distances = np.linalg.norm((rows[:, None] - rows[None, :]) / 1000, axis=2)
    np.fill_diagonal(distances, np.inf)
    sorted_distances = np.sort(distances, axis=1)

    slider_bounds = joint_slider_limits(joint_window)
    reachable = np.flatnonzero(np.all((rows >= slider_bounds[:, 0]) & (rows <= slider_bounds[:, 1]), axis=1))

    def pick(neighbors, indexes):
        return min(indexes, key=lambda index: (
            sorted_distances[index, neighbors-1],
            sorted_distances[index, :neighbors].mean(),
            tuple(rows[index]),
        ))

    neighbors = 15
    index = pick(neighbors, reachable)
    unrestricted = pick(neighbors, range(len(train)))
    return dict(records=len(train), nearest_other=neighbors, target_mdeg=rows[index].tolist(),
                neighbor_radius_deg=round(float(sorted_distances[index, neighbors-1]), 6),
                neighbor_average_deg=round(float(sorted_distances[index, :neighbors].mean()), 6),
                neighbors_within_1_degree=int((distances[index] <= 1).sum()),
                neighbors_within_2_degrees=int((distances[index] <= 2).sum()),
                source_ordinal=int(index) + 1, metadata_sha256=metadata_hash,
                existing_slider_candidates=len(reachable),
                slider_j5_max_deg=round(float(slider_bounds[4,1])/1000, 6),
                unrestricted_j5_deg=float(rows[unrestricted,4])/1000,
                unrestricted_radius_deg=round(float(sorted_distances[unrestricted, neighbors-1]), 6),
                sensitivity_target_ordinals={str(k): int(pick(k, reachable)) + 1 for k in (5, 8, 10, 12, 20)})


if __name__ == '__main__':
    print(json.dumps(select_start(*map(Path, sys.argv[1:]))))
