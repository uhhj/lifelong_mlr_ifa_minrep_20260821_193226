"""Extend the prior independent USB audit with review outcome and pressure-cycle counts."""
import argparse
import bisect
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"piper_pika_retry_20261204"))
from bench import metrics
from read_wire import analyze, packets, segments, DECODER


def attempts(path):
    wire=analyze(path)
    data=bytearray()
    offsets,times,commands=[],[],[]
    for ns,p in packets(path):
        if p[8:11]==b"C\x03\x82" and len(p)>64:
            offsets.append(len(data))
            times.append(ns)
            data.extend(p[64:])
        elif p[8:11]==b"S\x03\x02":
            commands.append((ns,p[64:]))
    positions=[p for _,p in commands if p[0]==23]
    first=wire["positions"][0]["wall_ns"]
    off=next(t for t,p in commands if p[0]==10)
    records=[]
    for a,b,ok in segments(bytes(data)):
        if ok:
            obj,used=DECODER.raw_decode(bytes(data[a:b]).decode("ascii",errors="replace"))
            records.append((times[bisect.bisect_right(offsets,a+used-1)-1],
                            obj["motorstatus"]["Status"],obj["motorstatus"]["Voltage"],obj["motor"]["Current"]))
    stats=[]
    for i,v in enumerate(wire["positions"]):
        lo=v["wall_ns"]
        hi=wire["positions"][i+1]["wall_ns"] if i+1<len(positions) else off
        entries=[r for r in records if lo<=r[0]<hi]
        stats.append(dict(submit_ms=round((lo-first)/1e6,3),seven_bytes=positions[i].hex(),
            transfer_complete_ms=v["out_complete_delay_ms"],
            full_motor_reports=len(entries),states=sorted({r[1] for r in entries}),
            voltage_v=sorted({r[2] for r in entries}),current_raw_range=[f(r[3] for r in entries) for f in (min,max)] if entries else None,
            width_range_mm=v["width_range_mm"],speed_range_rad_s=v["speed_range_rad_s"],
            after_write_12ms=v["windows"]["completion"]))
    return stats,round((off-first)/1e6,3)


def read_trial(path):
    result=metrics(path)
    rows=[json.loads(line) for line in (path/"live.jsonl").read_bytes().splitlines()]
    off=next(r["wall_ns"] for r in rows if r["event"] in ("strict_stop","disable_write_return"))
    on=next(r["wall_ns"] for r in rows if r["event"]=="strict_tx" and r["opcode"]==11)
    review=None
    jumps=[]
    start=None
    settled=[]
    for r in rows:
        event=r["event"]
        if event=="position_request":
            start=r["target_mm"]
        if event=="target_settled":
            settled.append(start)
        if event=="strict_hold":
            review=r
            if review["kind"]=="low_speed_position_jump" and on<=r["wall_ns"]<=off:
                jumps.append(dict(start_ns=r["wall_ns"],goal_mm=start,duration_ms=None,recovered=False))
        if event=="strict_hold_end" and review is not None:
            if jumps and review["wall_ns"]==jumps[-1]["start_ns"]:
                jumps[-1].update(duration_ms=round(r["ms"],3),recovered=r["recovered"])
            review=None
    for jump in jumps:
        del jump["start_ns"]
    result["jump_reviews"]=jumps
    result["settled_targets_mm"]=settled
    if not settled:
        result["max_settled_error_mm"]=None
    result["attempts"],result["first_submit_to_disable_ms"]=attempts(path/"wire.pcap")
    result["abnormal_uplink_rate_enabled"]=sum(result["active_bad"].values())/result["epoch_segment_count"]
    result["history_open_reached"]=any((a,b)==(52.7,60) for a,b in zip(settled,settled[1:]))
    result["history_close_reached"]=any((a,b)==(59,40) for a,b in zip(settled,settled[1:]))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    print(json.dumps(read_trial(parser.parse_args().directory),indent=2))
