"""Audit archived Pika target bytes and receiver fields. File inputs only."""
import argparse
import json
import re
import statistics
import struct
from pathlib import Path

FRAME = re.compile(rb'\{\s*"motor"\s*:\s*\{[^{}]*\}\s*,\s*"motorstatus"\s*:\s*\{[^{}]*\}\s*\}')
KEY = re.compile(rb'"([A-Za-z_][A-Za-z_0-9]*)"\s*:')
OLD_RUNS = ("223609", "224036", "224134", "231307")

def inventory(raw, sent):
    return dict(bytes=len(raw), complete_motor_frames=sum(1 for _ in FRAME.finditer(raw)),
                keys=sorted({s.decode() for s in KEY.findall(raw)}),
                non_ascii_or_control_except_whitespace=sum(c not in (9,10,13) and not 32<=c<=126 for c in raw),
                exact_binary_position_echoes=sum(raw.count(p) for p in set(sent)))

def angle(packet):
    if len(packet)!=7 or packet[0]!=22 or packet[-2:]!=b"\r\n":
        raise ValueError("Unexpected format of position write")
    return struct.unpack("<f",packet[1:5])[0]

def new_unit(root):
    run=root/"low_rate_trial"
    rows=[json.loads(line) for line in (run/"trace.jsonl").read_bytes().splitlines()]
    tx=[r for r in rows if r["kind"]=="write_return" and r["op"]=="position"]
    sent=[bytes.fromhex(r["hex"]) for r in tx]
    raw=(run/"raw.bin").read_bytes()
    motor=[json.loads(m.group())["motor"] for m in FRAME.finditer(raw)]
    rx=[r for r in rows if r["kind"]=="rx"]
    if len(rx)!=len(motor) or len(tx)!=2:
        raise ValueError("Incomplete pairing with original logs")
    for r,m in zip(rx,motor):
        if (r["current"],r["speed"])!=(m["Current"],m["Speed"]):
            raise ValueError("Samples are out of order")
    end_first=[m["Position"] for r,m in zip(rx,motor) if tx[0]["t"]<r["t"]<tx[1]["t"]]
    second=[(r,m) for r,m in zip(rx,motor) if r["t"]>tx[1]["t"]]
    target=angle(sent[1])
    index=next(i for i,(_,m) in enumerate(second) if m["Position"]>target)
    def sample(i):
        r,m=second[i]
        return dict(host_ms=round(1000*(r["t"]-tx[1]["t"]),3), rad=m["Position"],
                    current_ma=m["Current"], speed_rad_s=m["Speed"], width_mm=round(r["width"],3))
    def prior(w):
        return next(m["Position"] for r,m in reversed(list(zip(rx,motor))) if r["t"]<w["t"])
    return dict(captures={name:inventory(path.read_bytes(),sent) for name,path in
                [("initial",root/"stream.bin"),("trial",run/"raw.bin"),("after_stop",run/"post_stop.bin")]},
                position_writes=[dict(target_mm=w["target"],hex=p.hex(),rad=angle(p),
                                      prior_position_rad=prior(w)) for w,p in zip(tx,sent)],
                first_end_rad=statistics.median(end_first[-30:]),
                last_below_target=sample(index-1),first_above_target=sample(index),
                max_position_rad=max(m["Position"] for _,m in second),
                final_feedback_rad=second[-1][1]["Position"])

def old_unit(workspace, packet_reader):
    output={}
    pair_root=workspace.parent/"diagnostics"/"pika_usb_evidence"
    pairs=sorted(pair_root.glob("pair_20261202_*/pika.pcap"))
    for prefix in OLD_RUNS:
        trace,=(workspace/"policy_runs").glob("20261202_"+prefix+"_*/pika.jsonl")
        events=[json.loads(l) for l in trace.read_bytes().splitlines()]
        expected=sum(r["event"]=="pika_target_write_end" for r in events)
        candidates=[]
        for pair in pairs:
            real,mono=map(int,(pair.parent/"timeline.txt").read_text().split()[:2])
            start,end=[r["mono_ns"]+real-mono for r in (events[0],events[-1])]
            sent=[]
            inbound=bytearray()
            for t,packet in packet_reader(pair):
                if t>end: break
                if t<start: continue
                if packet[8:11]==b"S\x03\x02" and packet[64:65]==b"\x16":
                    payload=packet[64:]
                    angle(payload)
                    sent.append(payload)
                if packet[8:11]==b"C\x03\x82":
                    inbound.extend(packet[64:])
            if len(sent)==expected and sent:
                candidates.append(dict(sent=len(sent),last_target_rad=angle(sent[-1]),**inventory(inbound,sent)))
        if len(candidates)!=1:
            raise ValueError(f"Expected one matching capture for {prefix}, got {len(candidates)}")
        output[prefix]=candidates[0]
    return output

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("unit",choices=("original","replacement"))
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    if args.unit=="replacement":
        result=new_unit(args.root)
    else:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"piper_b1_pika_transport_isolation_20261202"))
        from audit import packets
        result=old_unit(args.root,packets)
    print(json.dumps(result,indent=2,sort_keys=True))
