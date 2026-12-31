"""Reconstruct elapsed intervals, timed loops, and logical replay payloads from archived metadata."""
from pathlib import Path
import hashlib
import json
import statistics
import sys

HERE = Path(__file__).resolve().parent
R = HERE.parent
SEEDS = (41, 42, 43)
STAGES = (6, 7, 8, 9)
S = {
    "OBJECT": R / "support_gate_full_s_object_20261028/final_readonly_20261029_201235/light",
    "GOAL": R / "support_gate_full_s_goal_20261029/final_readonly_20261030_111546/light",
}
C = R / "equal_optimizer_budget_cs_two_suites_20261030/final_readonly_20261031_065009/light"
inputs = {}


def read(path):
    raw = path.read_bytes()
    inputs[path.relative_to(R).as_posix()] = hashlib.sha256(raw).hexdigest()
    return raw.decode("utf-8-sig")


def data(path):
    return json.loads(read(path))


def spans(root, suite, arm):
    """Use the serial scheduler's job launch times, including handoff at two seed boundaries."""
    stamps = {}
    for path in sorted(root.parents[1].glob("check_readonly*/light/STATUS.json")):
        row = data(path)
        if row["phase"] not in ("train", "evaluate"):
            continue
        if arm == "C" and not row["case"].startswith(suite + "_"):
            continue
        seed = row["seed"] if arm == "S" else int(row["case"].split("_")[1])
        key = row["phase"], seed
        assert stamps.setdefault(key, row["time"]) == row["time"]
    points = [stamps["train", seed] for seed in SEEDS] + [stamps["evaluate", 41]]
    assert points == sorted(points)
    for handoff in root.glob("engineering*/*EXIT_OBSERVATION.json"):
        if arm == "S" or suite == "GOAL":
            observed = data(handoff)
            assert "NATURAL" in observed["status"] and 0 <= points[2] - observed["time"] < 1
    return points


def demonstration_counts(suite, seed, run):
    name = ("caet_v3_tac_eftr_object41/final_ALIGN_seed41_" if (suite, seed) == ("OBJECT", 41)
            else f"align_object_extension_goal_conditional/final_{suite}_{seed}_")
    src, = R.glob(name + "*/current")
    fmt = data(src / "MODAL_CONTRACT.json")
    assert (fmt["window"], len(fmt["token_order"]), fmt["embedding"]) == (8, 4, 512)
    previous = {}
    counts = []
    for stage in STAGES:
        manifest = src / f"ra_coreset/dataset_manifests/task{stage}.json"
        rows = data(manifest)["rows"]
        binding = data(run / f"TRAIN_INPUT_S_{stage}.json")
        assert inputs[manifest.relative_to(R).as_posix()] == binding["manifest_sha256"]
        old = {r["path"].split("/")[-1]: r["sha256"] for r in rows if int(r["task"]) < stage}
        assert old == previous
        selected = data(src / f"ra_coreset/storage/task{stage}.json")
        assert selected["before"] == previous
        assert len(selected["selected"]) == selected["K"] == selected["selection"]["quota"]
        for r in selected["selected"]:
            assert r["destination"] not in previous
            previous[r["destination"]] = r["sha256"]
        counts.append(len(previous))
    return counts


def costs(suite, arm):
    root = S[suite] if arm == "S" else C
    assert data(root.parent / "LOCAL_FINAL_AUDIT.json")["status"] == "PASS_COMPLETE_LOCAL_ACCEPTANCE"
    assert data(root / "STATUS.json")["phase"] == "complete"
    start = spans(root, suite, arm)
    rows = []
    for i, seed in enumerate(SEEDS):
        d = root / (f"seed{seed}" if arm == "S" else f"{suite}_{seed}")
        assert read(d / f"train_{arm}.exit").strip() == "0"
        training = data(d / f"TRAIN_{arm}.json")
        epochs = data(d / f"EPOCHS_{arm}.json")
        assert len(epochs) == training["epochs"] == (400 if arm == "S" else 700)
        assert set(e["stage"] for e in epochs) == set(STAGES)
        loop = sum(e["seconds"] for e in epochs)
        assert abs(loop - training["summed_epoch_seconds"]) < 1e-5
        calls = training["physical_optimizer_calls"]
        assert calls == (195300 if suite == "OBJECT" else 142200)
        wall = start[i + 1] - start[i]
        assert start[i + 1] <= data(d / "EVALUATION_STARTED.json")["time"]
        row = dict(seed=seed, optimizer_calls=calls, elapsed_h=wall / 3600, epoch_loops_h=loop / 3600)
        collection = 0.0
        if arm == "S":
            assert training["training_collection_episodes"] == 40
            count = frames = 0
            demo = demonstration_counts(suite, seed, d)
            for t, n in zip(STAGES, demo):
                m = data(d / f"MEMORY_S_{t}.json")
                assert m["status"] == "PASS_FROZEN_ACQUISITION_MEMORY"
                assert m["training_attempts"] == 10 and m["optimizer_updates"] == 0
                assert m["count"] == len(m["rows"]) <= m["limit"] == 128
                assert read(d / f"collect_S_{t}.exit").strip() == "0"
                assert m["terminal_task_unused_for_future_training"] == (t == 9)
                assert start[i] < data(d / f"COLLECTION_STARTED_S_{t}.json")["time"] < start[i+1]
                assert all(r["source"] == "online" and 1 <= r["length"] <= 8 for r in m["rows"])
                collection += m["seconds"]
                count += m["count"]
                frames += sum(r["length"] for r in m["rows"])
                if t in (8, 9):
                    # Logical FP32 payload only. No archive sizes or process memory are inferred.
                    prefix = "entering_task9" if t == 8 else "after_task9"
                    row[prefix + "_demo_windows"] = n
                    row[prefix + "_demo_latent_MiB"] = n * 8 * 4 * 512 * 4 / 2**20
                    row[prefix + "_success_windows"] = count
                    row[prefix + "_success_frames"] = frames
                    row[prefix + "_success_MiB"] = (frames * 4 * 512 + count * 14) * 4 / 2**20
            row["collection_min"] = collection / 60
            row["collection_share_pct"] = collection * 100 / wall
        assert wall > loop + collection > 0
        row["other_min"] = (wall - loop - collection) / 60
        rows.append(row)
    summary = {}
    for key in rows[0]:
        if key == "seed":
            continue
        values = [r[key] for r in rows]
        summary[key] = [round(statistics.mean(values), 6), round(statistics.stdev(values), 6)]
    return dict(per_seed=[{k:round(v, 6) for k,v in r.items()} for r in rows], mean_sample_sd=summary)


def profile():
    base = S["OBJECT"].parents[1]
    path = base / "capacity_readonly_20261029_093957/EVIDENCE.json"
    x = data(path)
    assert inputs[path.relative_to(R).as_posix()] == "4325b8f5b31a40f9041e48dd62bf088545838d6b0b672a18f3bbe8ad26adc26c"
    assert x["seed"] == 42 and {r["stage"] for r in x["new_epoch_rows"]} == {8}
    vals = [int(r["gpu"]["out"].strip().split(",")[-1]) for r in x["samples"] if r["gpu"]["rc"] == 0]
    assert len(vals) == len(x["samples"]) == 60
    return dict(suite="OBJECT", seed=42, task=8, samples=len(vals),
                device_used_MiB_min=min(vals), device_used_MiB_max=max(vals),
                sample_span_s=round(x["samples"][-1]["time"] - x["samples"][0]["time"], 3))


def interactions(suite):
    import csv
    from statistics import mean, stdev
    base = R / "debr_ex_diagnostics_20261227"
    cells = list(csv.DictReader(read(base / "per_seed.csv").splitlines()))
    probes = [json.loads(s) for s in read(base / "probe.jsonl").splitlines()]
    checks = list(csv.DictReader(read(base / "auc_contrasts.csv").splitlines()))
    published = next(c for c in checks if c["suite"] == suite and c["contrast"] == "interaction")
    arms = {"RA_EX":1, "RA":-1, "Random_EX":-1, "Random":1}
    delta = []
    for seed in SEEDS:
        group = [r for r in cells if r["suite"] == suite and int(r["seed"]) == seed and r["group"] in arms]
        assert len(group) == 4 and {r["group"] for r in group} == set(arms)
        assert len({r["p6_6"] for r in group}) == 1
        values = {}
        for r in group:
            def score(s, t):
                v = float(r[f"p{s}_{t}"])
                assert 0 <= v <= 100 and v % 5 == 0
                return v
            diagonal = sum(score(t, t) / (10-t) for t in STAGES) / 4
            later = sum(score(s, t) / (10-t) for t in STAGES for s in STAGES if s > t) / 4
            fwt = mean(score(t, t) for t in STAGES)
            assert abs(float(r["AUC"]) - diagonal - later) < 1e-8
            assert abs(float(r["FWT"]) - fwt) < 1e-8
            values[r["group"]] = dict(auc=diagonal + later, diagonal=diagonal, later=later, fwt=fwt)
        diff = {k:sum(values[g][k]*w for g,w in arms.items()) for k in values["RA"]}
        diff["ex_at_ra"] = values["RA_EX"]["auc"] - values["RA"]["auc"]
        diff["ex_at_random"] = values["Random_EX"]["auc"] - values["Random"]["auc"]
        assert abs(diff["auc"] - float(published["seed" + str(seed)])) < 1e-8
        delta.append(diff)
    stats = {}
    for k in delta[0]:
        samples = [r[k] for r in delta]
        stats[k] = dict(seed41_to_43=[round(x,6) for x in samples],
                        mean=round(mean(samples),6), sample_sd=round(stdev(samples),6))
    for k in ("mean","sd"):
        assert abs(float(published[k]) - stats["auc"]["sample_sd" if k == "sd" else "mean"]) < 1e-5
    for sel in ("RA","KCenter","Random"):
        geom = [r for r in probes if r["case"].startswith(suite + "_") and r["kind"] == "density" and r["sel"] == sel]
        assert len(geom) == 9 and {r["task"] for r in geom} == {6,7,8}
        stats[sel] = {k:round(mean(x[k] for x in geom),6) for k in ("dense10","sparse10","radius")}
        if sel != "KCenter":
            for ex in (0,1):
                rows = [r for r in probes if r["case"].startswith(suite + "_") and r["kind"] == "route"
                        and r["sel"] == sel and r["ex"] == ex]
                assert len(rows) == 9 and all(r["n"] == 192 for r in rows)
                stats[sel]["ex_" + str(ex)] = {k:round(mean(x[k] for x in rows),7)
                                                for k in ("hit","selected_cost","regret")}
    return stats


def main():
    if not __debug__:
        raise RuntimeError("Use standard Python with assertions enabled")
    results = {s: {"DEBR":costs(s, "S"), "CADL_matched":costs(s, "C")} for s in S}
    results["training_slice"] = profile()
    results["interaction_pp"] = {s:interactions(s) for s in S}
    results["source_count"] = len(inputs)
    results["source_digest"] = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    out = json.dumps(results, indent=2) + "\n"
    if sys.argv[1:] == ["--print"]:
        print(out, end="")
    else:
        assert json.loads((HERE / "summary.json").read_text(encoding="utf-8")) == results
        print("Verified archived costs for 12 timed runs, 24 collection stages, one GPU trace and 24 selector runs.")


if __name__ == "__main__":
    main()
