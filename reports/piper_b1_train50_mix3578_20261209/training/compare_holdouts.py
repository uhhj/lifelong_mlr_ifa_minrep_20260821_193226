"""Compare the two holdouts using original per-episode row numbers and image digests."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def digest(array):
    return sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def compare(old, new):
    metadata = [read(p / "metadata.json") for p in (old, new)]
    episodes = [{e["episode_id"]: e for e in m["episodes"]} for m in metadata]
    keys = ["images", "state", "command", "gripper_valid", "stamps_ns", "gap_after", "relative"]
    arrays = [{k: np.load(p / (k + ".npy"), mmap_mode="r") for k in keys} for p in (old, new)]
    prefixes = [np.load(p / "prefix.npy", mmap_mode="r") for p in (old, new)]
    result = {}
    for split in ("val", "test"):
        ids = [[e for e in items if items[e]["split"] == split] for items in episodes]
        assert ids[0] == ids[1] and len(ids[0]) == 8
        anchors = [np.load(p / (split + ".npy")) for p in (old, new)]
        evidence = []
        for name in ids[0]:
            pair = [m[name] for m in episodes]
            assert pair[0]["source_rows_inclusive"] == pair[1]["source_rows_inclusive"]
            hashed = []
            for idx, ep in enumerate(pair):
                low, high = ep["start"], ep["stop"]
                local = anchors[idx][(anchors[idx] >= low) & (anchors[idx] < high)] - low
                h = {"anchors": digest(local), "prefix": digest(prefixes[idx][ep["row"]])}
                for key in keys:
                    h[key] = digest(arrays[idx][key][low:high])
                hashed.append(h)
            assert hashed[0] == hashed[1], (split, name)
            evidence.append({"rank": pair[0]["reverse_rank"], "rows":pair[0]["source_rows_inclusive"], "sha256": hashed[0]})
        result[split] = evidence
    return result


if __name__ == "__main__":
    old, new = map(Path, sys.argv[1:3])
    print(json.dumps(compare(old, new), indent=2))
