"""Package per-episode outcomes and sensitivity to the timing of the first replan."""
import json
import sys
from pathlib import Path

MODES=("binary_15_50","continuous_open")

def summary(episodes,mode):
    vals=list(episodes.values())
    ms=[v["modes"][mode] for v in vals]
    return dict(n=len(ms),close_requested_any=sum(v["any_close"] for v in vals),
                close_requested_phase=sum(v["timely_request"] for v in vals),
                two_pull_blocks_after_request=sum(v["request_then_pull"] is not None for v in vals),
                standalone_two_pull_blocks=sum(v["unrestricted_pull"] is not None for v in vals),
                sent_close_any=sum(v["sent_close_any"] for v in ms),
                sent_close_in_phase=sum(v["sent_close_in_phase"] for v in ms),
                sent_le19_by_phase_end=sum(v["close19_by_phase_end"] for v in ms),
                sent_le19_any_post=sum(v["close19"] is not None for v in ms),
                sent_15_any_post=sum(v["close15"] is not None for v in ms),
                pull_before_stop=sum(v["pull"] is not None for v in ms),
                closed_then_pull=sum(v["joint"] is not None for v in ms),
                held_through_pair=sum(v["held_through_pull"] is not None for v in ms),
                jaw_stops=sum(v["stop"] is not None for v in ms),
                stops_with_measured_narrower=sum(v["stop"] is not None and v["stop"]["previous_mm"]>v["stop"]["feedback_mm"] for v in ms))

def package(main,others):
    outcomes={str(main["initial_chunk_steps"]):main["test"]}
    for run in others:
        assert run["weights_sha256"]==main["weights_sha256"] and run["test"].keys()==main["test"].keys()
        n=str(run["initial_chunk_steps"]);assert n not in outcomes
        outcomes[n]=run["test"]
    assert sorted(map(int,outcomes))==list(range(1,9))
    return dict(main=main,primary_summary={grp:{m:summary(main[grp],m) for m in MODES} for grp in ("test","field")},
                alignment_check={n:{m:dict(**summary(v,m),matched_ranks=[k for k,e in v.items() if e["modes"][m]["held_through_pull"] is not None])
                                    for m in MODES} for n,v in sorted(outcomes.items())})

if __name__=="__main__":
    # Each input is the output of replay.py with the indicated phase offset, 0 through 7.
    results=[json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
    assert len(results)==8 and results[0]["initial_chunk_steps"]==8
    print(json.dumps(package(results[0],results[1:]),indent=2))
