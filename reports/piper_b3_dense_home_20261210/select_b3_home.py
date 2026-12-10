"""Choose a B3 reset pose from the frozen training split on rlmi."""
import hashlib
import itertools
import json
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def command_mdeg(target):
    assert target["origin"] == "direct_can_rx"
    payloads = [bytes.fromhex(value) for value in target["frame_hex"][:3]]
    joints = [axis for frame in payloads for axis in struct.unpack(">ii", frame)]
    np.testing.assert_array_equal(joints, np.rint(np.rad2deg(target["joints_rad"]) * 1000))
    return joints, hashlib.sha256(b"".join(payloads)).hexdigest()


def select(run, recordings):
    cache = run / "cache"
    hashes = load(cache / "preflight.json")["hashes"]
    files = ("metadata.json", "selection.json", "state.npy", "command.npy")
    for name in files:
        assert sha256(cache / name) == hashes[name], name
    selection = load(cache / "selection.json")["splits"]
    assert {split: len(rows) for split, rows in selection.items()} == {"train": 50, "val": 8, "test": 8}
    metadata = load(cache / "metadata.json")
    episodes = [ep for ep in metadata["episodes"] if ep["split"] == "train"]
    assert len(episodes) == 50
    assert {ep["episode_id"] for ep in episodes} == {ep["id"] for ep in selection["train"]}
    audit = {ep["episode"]: ep for ep in load(run / "audit/episode_audit.json")}
    state = np.load(cache / "state.npy", mmap_mode="r")
    command = np.load(cache / "command.npy", mmap_mode="r")
    candidates = []
    for ep in episodes:
        episode_id = ep["episode_id"]
        record = recordings / episode_id
        entry = audit[episode_id]
        start_row, stop_row = ep["source_rows_inclusive"]
        assert entry["decision"] == "accepted" and entry["original_task"] == "B3"
        assert entry["original_outcome"] == "success" and stop_row >= start_row + 7
        assert [start_row, stop_row] == entry["training_rows_inclusive"]
        assert start_row == ep["trim_lo"]
        assert sha256(record / "episode_summary.json") == entry["source_hashes"]["summary_sha256"]
        alignment = record / "alignment.jsonl"
        assert sha256(alignment) == entry["source_hashes"]["alignment_sha256"]
        with alignment.open() as stream:
            rows = list(map(json.loads, itertools.islice(stream, start_row, start_row + 8)))
        first = rows[0]
        index = ep["start"]
        feedback = first["feedback"]["joints_rad"]
        np.testing.assert_array_equal(state[index, :6], np.asarray(feedback, dtype=state.dtype))
        np.testing.assert_array_equal(
            command[index, :6], np.asarray(first["target"]["joints_rad"], dtype=command.dtype)
        )
        target, packet_hash = command_mdeg(first["target"])
        candidates.append({
            "episode_id": episode_id, "group": ep["group"], "reverse_rank": ep["reverse_rank"],
            "source_row_zero_based": start_row, "cache_index_zero_based": index,
            "observed_feedback_mdeg": np.rint(np.rad2deg(feedback) * 1000).astype(int).tolist(),
            "target_mdeg": target, "source_joint_payload_sha256": packet_hash,
            "source_alignment_sha256": entry["source_hashes"]["alignment_sha256"],
            "first_eight_command_drift_mdeg": [
                int(np.max(np.abs(np.asarray(command_mdeg(row["target"])[0]) - target)))
                for row in rows
            ],
        })
    poses = np.asarray([c["observed_feedback_mdeg"] for c in candidates], dtype=float) / 1000
    pairwise = np.linalg.norm(poses[:, None, :] - poses[None, :, :], axis=2)
    np.fill_diagonal(pairwise, np.inf)
    ordered = np.sort(pairwise, axis=1)

    def winner(k):
        return min(range(len(poses)), key=lambda i: (
            ordered[i, k - 1], ordered[i, :k].mean(), candidates[i]["episode_id"]
        ))

    k = 12
    choice = winner(k)
    neighbor_indices = np.argsort(pairwise[choice], kind="stable")[:k]
    return {
        "training_split": len(episodes), "validation_split": 8, "test_split": 8,
        "selection_rule": "Smallest distance to the 12th nearest measured start; then lowest mean neighbor distance",
        "first_usable_training_row": True,
        "selected": candidates[choice],
        "verified_raw_recordings": len(episodes),
        "training_groups": Counter(c["group"] for c in candidates),
        "cache_sha256": {name: hashes[name] for name in files},
        "neighbors": k, "neighbor_radius_deg_l2": float(ordered[choice, k - 1]),
        "neighbor_mean_deg_l2": float(ordered[choice, :k].mean()),
        "neighbor_groups": Counter(candidates[i]["group"] for i in neighbor_indices),
        "sensitivity": {
            j: {"episode_id": candidates[winner(j)]["episode_id"],
                "offset_from_selected_deg_l2": float(np.linalg.norm(poses[winner(j)] - poses[choice]))}
            for j in range(8, 16)
        },
    }


if __name__ == "__main__":
    print(json.dumps(select(Path(sys.argv[1]), Path(sys.argv[2])), ensure_ascii=False, indent=2))
