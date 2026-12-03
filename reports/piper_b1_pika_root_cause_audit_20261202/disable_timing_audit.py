"""Align archived USB motor fields to the host disable. No hardware dependency."""
import argparse
import json
from pathlib import Path
from position_reference_audit import FRAME
from replacement_audit import sdk_width

def summarize(folder):
    log=[json.loads(s) for s in (folder/"trace.jsonl").read_bytes().splitlines()]
    observed=[r for r in log if r["kind"]=="rx"]
    packets=[json.loads(m.group()) for m in FRAME.finditer((folder/"raw.bin").read_bytes())]
    if len(packets)!=len(observed):
        raise ValueError("raw and decoded streams differ")
    start,=[r for r in log if r["kind"]=="write_return" and r.get("target")==60]
    off,=[r for r in log if r["kind"]=="write_return" and r["op"]=="disable"]
    stop,=[r for r in log if r["kind"]=="stopped"]
    confirm,=[r for r in log if r["kind"]=="disable_confirmed"]
    def elapsed(t):
        return round((t-start["t"])*1000,4)
    rows=[]
    for r,p in zip(observed,packets):
        m,s=p["motor"],p["motorstatus"]
        w=sdk_width(m["Position"])
        if (abs(r["width"]-w)>1e-7 or (r["current"],r["speed"],r["status"]) !=
                (m["Current"],m["Speed"],int(s["Status"],16))):
            raise ValueError("mismatched sample")
        if r["t"]>=start["t"]:
            rows.append(dict(ms=elapsed(r["t"]),mm=round(w,5),rad_s=m["Speed"],phase_ma=m["Current"],
                             bus_ma=s["BusCurrent"],status=s["Status"]))
    i=next(i for i,r in enumerate(rows) if r["mm"]>61.5)
    j=next(i for i,r in enumerate(rows) if r["mm"]>72)
    k=next(i for i,r in enumerate(rows) if r["status"]=="0x00")
    pre,hit=rows[i-1:i+1]
    post=[json.loads(m.group()) for m in FRAME.finditer((folder/"post_stop.bin").read_bytes())]
    stats=dict(goal_mm=start["target"], initial_mm=start["base"], guard_upper_mm=61.5,
               stop_ms=elapsed(stop["t"]), disable_host_request_ms=elapsed(off["request_t"]),
               disable_host_return_ms=elapsed(off["t"]), first_status_zero_ms=rows[k]["ms"],
               confirmed_ms=elapsed(confirm["t"]), first_above_72_ms=rows[j]["ms"],
               phase_current_range_from_cross_until_first_disabled_ma=[
                   min(r["phase_ma"] for r in rows[i:k]),max(r["phase_ma"] for r in rows[i:k])],
               host_secant_mm_s=round(1000*(hit["mm"]-pre["mm"])/(hit["ms"]-pre["ms"]),2),
               post_stop_frames=len(post),post_stop_phase_ma=sorted({p["motor"]["Current"] for p in post}),
               post_stop_bus_ma=sorted({p["motorstatus"]["BusCurrent"] for p in post}),
               rows=rows)
    return stats

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("capture",type=Path)
    print(json.dumps(summarize(parser.parse_args().capture),indent=2))
