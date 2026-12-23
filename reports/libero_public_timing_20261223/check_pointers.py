"""Compare archived SHA-256 metadata to the public LIBERO LFS pointers, without downloading demos."""
import json
from pathlib import Path
from urllib.request import urlopen

here = Path(__file__).resolve().parent
cases = json.loads((here.parent / "20261109_mlr_ifa_align_baseline" / "INPUT_AUDIT.json").read_text(encoding="utf-8-sig"))["cases"]
out = {}
for suite in ("GOAL", "OBJECT"):
    url = "https://huggingface.co/api/datasets/yifengzhu-hf/LIBERO-datasets/tree/main/libero_" + suite.lower()
    with urlopen(url, timeout=25) as stream:
        inventory = {row["path"]: row["lfs"]["oid"] for row in json.load(stream) if "lfs" in row}
    for task in ("6", "7", "8", "9"):
        rows = [cases[f"{suite}_{s}"]["labels"][task] for s in (41, 42, 43)]
        name = "/".join(rows[0]["hdf5"].split("/")[-2:])
        assert all(r["hdf5"].endswith("/" + name) and r["hdf5_sha256"] == inventory[name] for r in rows)
        out[suite + "_" + task] = dict(file=name, verified_sha256=inventory[name], verified_seeds=[41,42,43],
            source="https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/blob/main/" + name)
assert len(out) == 8
(here / "public_hashes.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("Matched",len(out),"unique public file pointers against the archived records for three seeds.")

