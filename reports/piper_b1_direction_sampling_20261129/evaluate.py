"""Compare both EMA policies on the frozen B1 evaluation windows and placement pairs."""
from pathlib import Path
import sys

import numpy as np

from sampling import DIRECTIONS, MANIFEST, direction, import_archived_inputs, read, sha, write

VERSIONS = ("expert", "original", "resampled")


def pack_stats(rows, phase):
    result = {}
    for variant in VERSIONS:
        results = [r[variant] for r in rows]
        if phase == "correct":
            signed = [r["projection_mm"] for r in results]
            result[variant] = dict(
                signed_median_mm=median(signed),
                distance_reduction_median_mm=median([r["advance_mm"] for r in results]),
                reversed=sum(v < 0 for v in signed),
                farther=sum(r["advance_mm"] < 0 for r in results),
            )
        else:
            dz = [r["z_mm"] for r in results]
            result[variant] = dict(
                dz_median_mm=median(dz), upward=sum(v > 0 for v in dz),
                level=sum(v == 0 for v in dz), level_or_upward=sum(v >= 0 for v in dz),
            )
    return dict(windows=len(rows), episodes=len({r["episode"] for r in rows}), versions=result)


def median(values):
    return round(float(np.median(values)), 6) if len(values) else None


def aggregate(doc):
    source = doc["windows"]
    summary = {}
    for group in ("regression", "archive", "all"):
        group_rows = [row for row in source if group == "all" or row["group"] == group]
        correction = [r for r in group_rows if r["phase"] == "correct"]
        descent = [r for r in group_rows if r["phase"] == "descend"]
        summary[group] = dict(
            episodes=doc["episode_counts"][group],
            correction_total=pack_stats(correction, "correct"),
            correction_by_direction={d:pack_stats([r for r in correction if r["direction"] == d], "correct")
                                     for d in DIRECTIONS},
            descent=pack_stats(descent, "descend"),
        )
    pair_scores = doc["pairs"]
    pair_summary = {}
    for view in ("overhead", "both"):
        pair_summary[view] = {}
        for label in ("all", *DIRECTIONS):
            direction_rows = [r for r in pair_scores if r["view"] == view and
                              (label == "all" or r["direction"] == label)]
            versions = {}
            for v in ("original", "resampled"):
                vals = [r[v] for r in direction_rows]
                pairs = {tuple(r["pair"]) for r in direction_rows}
                means = [np.mean([r[v] for r in direction_rows if tuple(r["pair"]) == p]) for p in pairs]
                versions[v] = dict(
                    median_mm=median(vals), toward_over_1mm=sum(x > 1 for x in vals),
                    away_over_1mm=sum(x < -1 for x in vals),
                    pair_toward_over_1mm=int(sum(x > 1 for x in means)) if label == "all" else None,
                    pair_away_over_1mm=int(sum(x < -1 for x in means)) if label == "all" else None,
                )
            pair_summary[view][label] = dict(swap_directions=len(direction_rows), versions=versions)
    return dict(episodes=doc["episode_counts"], parity_max_mm=doc["parity_max_mm"],
                identity=doc["identity"], groups=summary, placement_swaps=pair_summary)


def eval_policy(model, batch, obs=None):
    anchor = batch["action"][:,7]
    output = model.predict_action(batch["obs"] if obs is None else obs, a0=anchor, eps=torch.zeros_like(anchor))
    trajectory = output["action"][0].detach().float().cpu().numpy()
    assert trajectory.shape == (8,7) and np.isfinite(trajectory).all()
    return trajectory


def window_metrics(start, goal, vec, expert):
    along = expert[:2] / max(1e-12, np.linalg.norm(expert[:2]))
    return {
        "projection_mm":float(vec[:2] @ along),
        "advance_mm":float(np.linalg.norm(start[:2]-goal)-np.linalg.norm(start[:2]+vec[:2]-goal)),
        "z_mm":float(vec[2]),
    }


def evaluate():
    inp = import_archived_inputs()
    out = Path(__file__).resolve().parent
    model, station, stats = inp.init()
    cp = out / "run/epoch_50.pt"
    old = inp.root / "run/epoch_50.pt"
    saved = torch.load(cp, map_location="cpu", weights_only=True)
    original = torch.load(old, map_location="cpu", weights_only=True)
    assert saved["manifest_sha256"] == original["manifest_sha256"] == MANIFEST
    assert saved["epoch"] == original["epoch"] == 50 and saved["global_step"] == original["global_step"] == 15250
    assert saved["config"] == original["config"] and saved["stats"] == original["stats"] == stats
    candidate = inp.build_policy(stats,saved["config"])
    candidate.load_state_dict(saved["ema"],strict=True)
    candidate = candidate.cuda().eval()
    del saved, original
    models = {"original":model, "resampled":candidate}
    history = {}
    series = []
    max_error = 0.
    paired_info = read(inp.work / "offline_diagnostics/b1_vision_contrasts_20261124/final.json")["geometry"]
    pairs = paired_info["pairs"]
    assert len(pairs) == 16 and len({key for p in pairs for key in p}) == 32
    coverage = read(out / "coverage.json")
    assert len(coverage["episodes"]) == 50
    axes = np.array(coverage["axes_base_xy"])
    p_dir = Path(sys.argv[8])
    episode_counts = {}
    for group in ("regression", "archive"):
        ref = read(inp.last / f"windows_{group}.json")
        already = read(p_dir / f"paired_{group}.json")
        episode_counts[group] = len(ref)
        assert set(ref) == set(already)
        assert not set(ref).intersection(coverage["episodes"])
        for ep, rec in inp.subjects(group):
            c = rec["close"]
            selected = [r for r in ref[ep]["windows"] if r["grid"] and r["phase"] in ("correct","descend")]
            old_end = {r["t"]:np.array(r["variants"]["train_zero"]["end"]) for r in already[ep]["windows"] if r["grid"]}
            upto = max([c-18,*[r["t"] for r in selected]])+9
            frames, _, _, _ = inp.episode_arrays(rec, upto)
            _, _, _, _, tip, _, _, goal = inp.recorded(rec, station)
            for r in selected:
                t = r["t"]
                batch = frames.batch(torch.tensor([t],device="cuda"))
                starts = tip[t]
                actual = tip[t+8]-starts
                assert np.max(abs(actual-np.array(r["expert"]))) < 1e-4
                item = dict(episode=ep, group=group, frame=t, phase=r["phase"],
                            direction=direction(actual,axes) if r["phase"]=="correct" else None)
                item["expert"] = window_metrics(starts,goal,actual,actual)
                for name, m in models.items():
                    displacement = inp.xyz(station,eval_policy(m,batch)[-1])-starts
                    item[name] = window_metrics(starts,goal,displacement,actual)
                    if name == "original":
                        max_error = max(max_error,float(np.linalg.norm(displacement - old_end[t])))
                series.append(item)
            if group == "regression":
                t = c-18
                sample = frames.batch(torch.tensor([t],device="cuda"))
                history[ep] = (sample,rec["visual_goal"])
            del frames
            if len(series) and len(series) % 4 == 0:
                print(group, ep, len(series), flush=True)
    episode_counts["all"] = sum(episode_counts.values())
    assert episode_counts == dict(regression=32,archive=20,all=52)
    assert len([r for r in series if r["phase"]=="correct"]) == 183
    assert len([r for r in series if r["phase"]=="descend"]) == 29
    assert max_error < .02, max_error
    swaps = []
    for a, b in pairs:
        for recipient, donor in ((a,b),(b,a)):
            sample, goal = history[recipient]
            donor_batch, donor_goal = history[donor]
            delta = donor_goal - goal
            label = direction(delta, axes)
            unit = delta/np.linalg.norm(delta)
            initial = {n:inp.xyz(station,eval_policy(m,sample)[-1])[:2] for n,m in models.items()}
            for view in ("overhead", "both"):
                obs = dict(sample["obs"],overhead=donor_batch["obs"]["overhead"])
                if view == "both":
                    obs["wrist"] = donor_batch["obs"]["wrist"]
                outcome = dict(pair=[a,b], recipient=recipient, donor=donor, view=view, direction=label)
                for name,m in models.items():
                    moved = inp.xyz(station,eval_policy(m,sample,obs)[-1])[:2]-initial[name]
                    outcome[name] = float(moved @ unit)
                swaps.append(outcome)
    identity = dict(original_sha256=sha(old),resampled_sha256=sha(cp),epochs=50,optimizer_updates=15250,
                    manifest_sha256=MANIFEST, index_sha256=coverage["index_sha256"])
    result = dict(windows=series,pairs=swaps,episode_counts=episode_counts,identity=identity,parity_max_mm=max_error)
    write(out/"window_metrics_private.json",result)
    write(out/"metrics.json",aggregate(result))
    print("Evaluation complete",len(series),len(swaps),flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "recompute":
        here = Path(__file__).resolve().parent
        # Read-only check independent of the GPU, archived images and checkpoints.
        document = read(here/"window_metrics_private.json")
        assert aggregate(document) == read(here/"metrics.json")
        print("Window metrics reproducible")
    else:
        import torch

        with torch.inference_mode():
            evaluate()
