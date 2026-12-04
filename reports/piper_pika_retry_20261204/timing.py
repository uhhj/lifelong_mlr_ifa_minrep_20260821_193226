"""Offline USB completion times of four equal position writes and nearby motor reports."""
import argparse
import bisect
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper_pika_posvel_steps_20261203"))
from read_wire import analyze, packets, segments, width


def compare(path):
    src = path / "wire.pcap"
    wire = analyze(src)
    stream = bytearray()
    offsets, times, completions = [], [], {}
    submissions = {}
    for t, p in packets(src):
        if p[8:11] == b"C\x03\x82" and len(p) > 64:
            offsets.append(len(stream))
            times.append(t)
            stream.extend(p[64:])
        elif p[8:11] == b"S\x03\x02":
            submissions[p[:8]] = t
        elif p[8:11] == b"C\x03\x02" and p[:8] in submissions:
            completions[submissions.pop(p[:8])] = t

    def at(offset):
        return times[bisect.bisect_right(offsets, offset) - 1]

    reports = []
    for a, b, valid in segments(bytes(stream)):
        # Use the last observed byte of the segment, not the next header that reveals truncation.
        payload = bytes(stream[a:b]).rstrip()
        motor = json.loads(payload)["motor"] if valid else None
        state = json.loads(payload)["motorstatus"] if valid else None
        reports.append((at(a), at(a+len(payload)-1), valid, motor, state, len(payload), at(b)))
    log = [json.loads(line) for line in (path/"live.jsonl").read_bytes().splitlines()]
    cases = []
    for w in wire["positions"]:
        if abs(w["target_equiv_mm"]-66) > .025:
            continue
        ref = completions[w["wall_ns"]]
        ms = lambda t: round((t-ref)/1e6, 3)
        local = [v for v in reports if v[0]<=ref+30_000_000 and v[1]>=ref-30_000_000]
        nearest = min((v for v in local if not v[2]), key=lambda v: abs(v[1]-ref))
        prev = next(v for v in reversed(local) if v[2] and v[1]<ref)
        settled = next(e for e in reversed(log) if e["wall_ns"]<ref and e["event"]=="target_settled")
        cases.append(dict(previous_settled_to_write_ms=-ms(settled["wall_ns"]),
            previous_settled_target=settled["target_mm"], last_good_ms=ms(prev[1]),
            last_good_width_mm=round(width(prev[3]["Position"]),4), last_good_speed=prev[3]["Speed"],
            status=prev[4]["Status"], voltage=prev[4]["Voltage"],
            nearest_bad_first_last_next_header_ms=[ms(nearest[i]) for i in (0,1,6)],
            bad_spans_write_on_usb_clock=nearest[0]<=ref<=nearest[1],bad_bytes=nearest[5],
            neighboring_segments=[dict(first_ms=ms(v[0]),last_ms=ms(v[1]),valid=v[2]) for v in local]))
    assert len(cases)==4
    return dict(sha256=hashlib.sha256(src.read_bytes()).hexdigest(), cases=cases)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    print(json.dumps(compare(parser.parse_args().directory),indent=2))
