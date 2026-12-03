"""Regenerate public aggregate evidence from four private capture directories."""
import argparse
import json
from pathlib import Path

from read_wire import analyze, packets
from strict_transport import motor_events, width
from trial_summary import summarize
from verify_strict import check
from zero_event import audit


def strict_trial(directory):
    result=summarize(directory)
    timeline=[]
    tx=[]
    buffer=bytearray()
    for ns,p in packets(directory/"wire.pcap"):
        if p[8:11]==b"C\x03\x82" and len(p)>64:
            buffer.extend(p[64:])
            timeline.extend((ns,obj) for obj in motor_events(buffer) if obj is not None)
        elif p[8:11]==b"S\x03\x02":
            tx.append((ns,p[64]))
    stop=next(t for t,c in tx if c==10)
    last_target=max(t for t,c in tx if c==23 and t<stop)
    i=next(i for i,(ns,v) in enumerate(timeline) if last_target<ns<stop and v["motor"]["Position"]<0)
    before,bad,after=timeline[i-1:i+2]
    assert before[1]["motor"]["Speed"]==bad[1]["motor"]["Speed"]==after[1]["motor"]["Speed"]==0.
    assert before[1]["motor"]["Position"]==after[1]["motor"]["Position"]
    log=[json.loads(line) for line in (directory/"live.jsonl").read_bytes().splitlines()]
    holds=[]
    active=None
    for r in log:
        if r["event"]=="strict_hold":
            assert active is None
            active=r["wall_ns"]
        if r["event"]=="strict_hold_end":
            assert active is not None
            writes=sum(active<=ns<r["wall_ns"] and c==23 for ns,c in tx)
            holds.append(dict(ms=round(r["ms"],3),recovered=r["recovered"],position_writes=writes))
            active=None
    assert active is None and not any(h["position_writes"] for h in holds)
    settled=[r for r in log if r["event"]=="target_settled"]
    result.update(max_settled_error_mm=round(max(abs(r["mm"]-r["target_mm"]) for r in settled),5),
                  completed_full_cycles=len(settled)//2, hold_windows=holds,
                  trigger_ms_after_position_write=round((bad[0]-last_target)/1e6,3),
                  trigger_ms_after_host_settled=round((bad[0]-settled[-1]["wall_ns"])/1e6,3),
                  trigger_to_usb_disable_submit_ms=round((stop-bad[0])/1e6,3),
                  strict_stop_reason=next(r["reason"] for r in log if r["event"]=="strict_stop"),
                  trigger_frames=[dict(ms_from_bad=round((t-bad[0])/1e6,3),angle_rad=v["motor"]["Position"],
                    speed_rad_s=v["motor"]["Speed"],current_raw=v["motor"]["Current"],
                    voltage_v=v["motorstatus"]["Voltage"],status=v["motorstatus"]["Status"]) for t,v in (before,bad,after)],
                  last_passive_width_mm=round(width(result["after"]["last"][0]),5))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("first","steps","stock","strict"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    evidence=dict(original_small_step=analyze(a.first/"wire.pcap"),staircase=summarize(a.steps),
                  stock_pressure=summarize(a.stock), stock_bad_field=audit(a.stock),
                  offline_strict=check(a.stock,Path(__file__).parent), strict_pressure=strict_trial(a.strict))
    print(json.dumps(evidence,indent=2))


if __name__=="__main__":
    main()
