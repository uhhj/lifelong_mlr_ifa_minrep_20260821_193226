"""Post-selection check across all archived EMA snapshots. Never used to select checkpoints."""

import sys
from pathlib import Path
import cv2
import torch

base = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(base / "code"))
from train5 import read, Dataset, ROOT, REF, T, load_ema
from replay5 import direction, load_archive, score


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    audited = read(ROOT / "final_audit.json")
    c10 = read(REF / "final_audit.json")["field"]["C10"]
    arcs = [load_archive(r["window"]) for r in c10]
    dest = ROOT / "postcheck"
    for g in "IJKLM":
        d = ROOT / "variants" / g
        ds = Dataset(g)
        axis, point = direction(ds)
        pre = read(d / "preflight.json")
        status = read(d / "weights/status.json")
        for epoch in range(5, 51, 5):
            w = d / "weights" / f"ema_{epoch:03d}.pt"
            out = dest / f"{g}_{epoch:03d}.json"
            sig = T.file_hash(w)
            assert sig == status["sha"][w.name]
            if out.exists():
                prior = read(out)
                assert prior["weight"] == sig and prior["audit"] == T.file_hash(ROOT / "final_audit.json")
                continue
            net = load_ema(ds, w, pre)
            results = [score(ds, net, a, axis, point, r) for r, a in zip(c10, arcs)]
            del net
            for r, original in zip(results, audited["field"][g]):
                assert r["archive_sha256"] == original["archive_sha256"]
                assert r["input_sha256"] == original["input_sha256"]
                if epoch == audited["selection"][g]["epoch"]:
                    for k in [
                        "joint_pairs",
                        "joint_blocks",
                        "hold_pairs",
                        "exact_pairs",
                        "changes",
                        "over5",
                    ]:
                        assert r[k] == original[k]
                    for i, j in zip(r["detail"], original["detail"]):
                        assert i["intent"] == j["intent"] and abs(i["mm"] - j["mm"]) < 0.01
            T.json_write(
                out,
                dict(
                    group=g,
                    epoch=epoch,
                    weight=sig,
                    field=results,
                    audit=T.file_hash(ROOT / "final_audit.json"),
                ),
            )
            print(g, epoch, sum(r["joint_pairs"] > 0 for r in results), flush=True)
    print("postcheck_complete", flush=True)


if __name__ == "__main__":
    main()
