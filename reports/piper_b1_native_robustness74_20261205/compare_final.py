"""Summarize paired B1 acceptance results without exporting per-episode data."""
import argparse
import json
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_bytes())


def paired(rows,axis):
    old=[abs(r["model"]["native"]["feedback_error_mm"][axis]) for r in rows]
    new=[abs(r["model"]["augmented"]["feedback_error_mm"][axis]) for r in rows]
    delta=[n-o for o,n in zip(old,new)]
    return {
        "baseline_median_mm": statistics.median(old),
        "augmented_median_mm": statistics.median(new),
        "paired_median_change_mm": statistics.median(delta),
        "improved_episodes": sum(v < -1e-3 for v in delta),
        "worsened_episodes": sum(v > 1e-3 for v in delta),
    }


def main(acceptance, prior, output):
    final=read(acceptance/"summary.json")
    replay=read(acceptance/"replay.json")
    prior_audit=read(prior)
    separate=set(replay["metrics"]["separate_nov20"])
    rows=[r for r in replay["windows"] if r["gap"]==18 and r["id"] not in separate]
    assert len(rows)==len({r["id"] for r in rows})==23
    old,new=(final["field"][name] for name in ("native","augmented"))
    assert old["sha256"]!=new["sha256"]
    z_at_fork=float(prior_audit["first_differences"]["elapsed_z"]["field"][1])
    def fork(r):
        item=r["cases"]["15"]
        assert abs(item["sec"]-.545)<.002
        return dict(target_z_mm=item["z_mm"], delta_z_to_feedback_mm=item["z_mm"]-z_at_fork)
    def low(r):
        item=r["cases"]["117"]
        assert abs(item["sec"]-4.112)<.002
        return dict(eighth_step_lateral_mm=item["lateral_mm"], lowest_target_z_mm=item["lowest_target_z_mm"],
                    eighth_step_width_mm=item["opening_mm"],
                    close_3frame_anywhere_s=r["stream_closes_s"],close_3frame_near_low_s=r["stream_near_low_closes_s"],
                    min_width_near_low_mm=r["stream_near_low_min_width_mm"])
    result={
        "weights_sha256": {name:final["field"][name]["sha256"] for name in ("native","augmented")},
        "heldout_episodes": len(rows),
        "heldout_forward": paired(rows,0),
        "heldout_lateral": paired(rows,1),
        "fork_feedback_z_mm": z_at_fork,
        "fork": {name:fork(r) for name,r in (("native",old),("augmented",new))},
        "lowest_pose": {name:low(r) for name,r in (("native",old),("augmented",new))},
        "lowest_pose_side_improved_mm":abs(old["cases"]["117"]["lateral_mm"])-abs(new["cases"]["117"]["lateral_mm"]),
        "checks": final["checks"],
        "offline_acceptance_passed":final["proceed_to_supervised_rehearsal"],
    }
    assert abs(result["heldout_forward"]["baseline_median_mm"]-7.833)<.05
    assert abs(result["heldout_lateral"]["baseline_median_mm"]-2.760)<.05
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("acceptance","prior","output"):
        parser.add_argument(arg,type=Path)
    main(**vars(parser.parse_args()))
