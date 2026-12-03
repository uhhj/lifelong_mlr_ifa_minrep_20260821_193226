"""Compare repeated 66 mm USB writes and their subsequent drive reports, offline."""
import argparse
import bisect
import json
from pathlib import Path
import statistics
import struct
import sys

REPORTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPORTS / "piper_pika_recheck_20261203"))
from bench_stats import summarize
from read_wire import DECODER, MOTOR, analyze, packets, width


def compare(directory):
    source = directory / "wire.pcap"
    wire = analyze(source)
    summary = summarize(directory)
    incoming = bytearray()
    offsets, times, outgoing = [], [], []
    for timestamp, packet in packets(source):
        if packet[8:11] == b"C\x03\x82" and len(packet) > 64:
            offsets.append(len(incoming))
            times.append(timestamp)
            incoming.extend(packet[64:])
        elif packet[8:11] == b"S\x03\x02":
            outgoing.append((timestamp, packet[64:]))

    text = incoming.decode("ascii", errors="replace")
    samples = []
    for marker in MOTOR.finditer(incoming):
        try:
            record, end = DECODER.raw_decode(text, marker.start())
            motor, status = record["motor"], record["motorstatus"]
            sample = (width(motor["Position"]), motor["Current"], status["Voltage"], status["Status"])
        except (KeyError, ValueError):
            continue
        timestamp = times[bisect.bisect_right(offsets, end - 1) - 1]
        samples.append((timestamp, *sample))

    writes = {p["wall_ns"]: p for p in wire["positions"]}
    comparisons = []
    for (start, payload), (finish, _) in zip(outgoing, outgoing[1:]):
        if start not in writes:
            continue
        target = writes[start]
        if abs(target["target_equiv_mm"] - 66) > 0.025:
            continue
        measured = [row for row in samples if start <= row[0] < finish]
        assert len(measured) == target["n_motor"] and target["out_of_range_angle_samples"] == 0
        onset = next((t for t, mm, *_ in measured if mm - target["start_mm"] >= 1), None)
        current = [r[2] for r in measured]
        volts = [r[3] for r in measured]
        comparisons.append(dict(
            target_mm=target["target_equiv_mm"], angle_rad=struct.unpack_from("<f", payload, 1)[0],
            bytes_hex=payload.hex(), usb_out_complete_ms=target["out_complete_delay_ms"],
            before_next_write_ms=round((finish-start)/1e6, 3),
            valid_samples=len(measured), width_range_mm=target["width_range_mm"],
            speed_range_rad_s=target["speed_range_rad_s"],
            first_1mm_ms=None if onset is None else round((onset-start)/1e6, 3),
            voltage_range_v=[min(volts), max(volts)], state=sorted({r[4] for r in measured}),
            current_raw_min_median_max=[min(current), statistics.median(current), max(current)],
            after_write_12ms=target["windows"]["completion"]))
    assert len(comparisons) == 4 and len({r["bytes_hex"] for r in comparisons}) == 1
    reached = {k: v for k, v in summary.items() if k not in ("stop_window", "usb_feedback_near_stop")}
    return dict(summary=reached, opens_to_66=comparisons, first_close=wire["positions"][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(compare(parser.parse_args().directory), indent=2))
