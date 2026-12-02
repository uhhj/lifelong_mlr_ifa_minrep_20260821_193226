"""Read closed usbmon, SocketCAN and execution records. Does not open device nodes."""
import ast
import base64
import bisect
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile

from capture_pair import can_usb_filter

def packets(path):
    with path.open("rb") as fh:
        header = fh.read(24)
        if header[:4] != bytes.fromhex("d4c3b2a1") or struct.unpack_from("<I", header, 20)[0] != 220:
            raise ValueError("Expected little-endian Linux USB mmapped pcap")
        while record := fh.read(16):
            sec, us, captured, _ = struct.unpack("<IIII", record)
            data = fh.read(captured)
            if len(data) != captured or len(data) < 64:
                raise ValueError("Incomplete USB packet")
            yield (sec * 1000000 + us) * 1000, data


def width_targets(pair):
    wall, mono = map(int, (pair / "timeline.txt").read_text().split()[:2])
    writes, received = [], bytearray()
    for stamp, p in packets(pair / "pika.pcap"):
        if p[8:11] == b"S\x03\x02" and p[64:65] == b"\x16":
            assert len(p) == 71 and p[-2:] == b"\r\n"
            writes.append((stamp - wall + mono, p[64:]))
        if p[8:11] == b"C\x03\x82" and len(p) > 64:
            received.extend(p[64:])
    ident = {k:sorted({v.decode() for v in re.findall(b'"'+k.encode()+rb'"\s*:\s*"([^"]+)"',received)})
             for k in ("Product", "Version")}
    return writes, ident


def incident(path, writes):
    trace = [json.loads(l) for l in (path / "pika.jsonl").read_bytes().splitlines()]
    stop = next(r["mono_ns"] for r in trace if r["event"] == "stop_requested")
    samples = []
    for r in trace:
        for f in r.get("frames", []):
            motor = json.loads(base64.b64decode(f["raw_b64"]))["motor"]
            samples.append((f["rx_ns"], motor["Current"], motor["Speed"]))
    onset = next(t for t, ma, _ in samples if stop-55_000_000 <= t < stop and ma > 500)
    start = trace[0]["mono_ns"]
    before = [(t, b) for t, b in writes if start <= t <= onset]
    last, payload = before[-1]
    earlier = [t for t,b in before[:-1] if b == payload]
    normal_speeds = [abs(v) for t,_,v in samples if earlier and earlier[-1]<t<=earlier[-1]+20_000_000]
    return dict(run=path.name, write_to_first_high_current_ms=round((onset-last)/1e6,3),
                angle_payload_contains_CR_LF_XON_XOFF=any(v in (10,13,17,19) for v in payload[1:5]),
                same_payload_earlier_in_run=len(earlier),
                earlier_to_precursor_ms=round((last-earlier[-1])/1e6,3) if earlier else None,
                first_20ms_after_earlier_max_abs_rad_s=max(normal_speeds) if normal_speeds else None)


def gs_packet(packet):
    if len(packet) < 84:
        return None
    echo, can_id, dlc, channel = struct.unpack_from("<IIBB", packet, 64)
    if dlc != 8 or channel != 0 or can_id > 0x7ff:
        return None
    return echo, can_id, packet[76:84]


def capture_drop_count(stderr, window_end_ns):
    with stderr.open("r") as fh:
        lines = fh.read().splitlines()
        stat = os.fstat(fh.fileno())
    if not lines or stat.st_mtime_ns < window_end_ns:
        return None
    # tcpdump prints three final lines, or one cumulative SIGUSR1 status line while running.
    match = re.fullmatch(r"(?:tcpdump: \d+ packets? captured, \d+ packets? received by filter, )?(\d+) packets? dropped by kernel", lines[-1])
    return int(match[1]) if match else None


def command_window(pair, session):
    path = pair / "can-usb.pcap"
    if not path.exists():
        return dict(coverage="historical host CAN USB traffic unavailable")
    timeline = (pair / "timeline.txt").read_text()
    _, _, dev, send, recv = ast.literal_eval(re.search(r"gs_usb=(\([^\n]+\))",timeline)[1])
    clock_pair = list(map(int,timeline.split()[:2]))
    rows = [json.loads(l) for l in (session / "pika.jsonl").read_bytes().splitlines()]
    offset = clock_pair[0] - clock_pair[1]
    begin, end = rows[0]["mono_ns"] + offset, rows[-1]["mono_ns"] + offset
    counts = Counter()
    anchors = []
    for t, raw in packets(path):
        if t > end + 100_000_000:
            break
        if raw[11] != dev:
            raise ValueError("Wrong gs_usb device")
        parsed = gs_packet(raw)
        if parsed is None:
            continue
        echo,cid,data = parsed
        if cid == 0x2a1 and raw[10] == recv and raw[8] == ord("C"):
            anchors.append(t)
        if begin <= t <= end and cid in (0x150,0x159):
            if raw[10] == send and raw[8] == ord("S"):
                counts[f"host_submit_{cid:03x}"] += 1
            elif raw[10] == recv and raw[8] == ord("C"):
                counts[f"{'bus_rx' if echo==0xffffffff else 'tx_echo'}_{cid:03x}"] += 1
    nearby = [t for t in anchors if begin-100_000_000 <= t <= end+100_000_000]
    bracketed = bool(nearby and nearby[0] <= begin <= end <= nearby[-1])
    largest_gap = max((b-a for a,b in zip(nearby,nearby[1:])),default=0)
    clean = capture_drop_count(pair / "can-usb.stderr", end) == 0
    confirmed = bracketed and largest_gap <= 50_000_000 and clean
    return dict(coverage="bracketed" if confirmed else "incomplete",
                max_anchor_gap_ms=round(largest_gap/1e6,3), zero_kernel_drops=clean,
                host_stop_visible=bool(counts["host_submit_150"]),
                no_host_gripper_writes_verified=bool(confirmed and counts["host_submit_150"]
                                                     and not counts["host_submit_159"]), counts=dict(counts))


def check_can_capture(folder):
    timeline = (folder / "timeline.txt").read_text()
    _, _, dev, send, receive = ast.literal_eval(re.search(r"gs_usb=(\([^\n]+\))",timeline)[1])
    can_log = []
    for l in (folder / "can.log").read_text().splitlines():
        m = re.fullmatch(r"\((\d+)\.(\d+)\)\s+can0\s+2A1#([\dA-F]{16})",l)
        if m:
            can_log.append((int(m[1])*10**9 + int(m[2].ljust(9,"0")), bytes.fromhex(m[3])))
    by_data = {}
    for t, data in can_log:
        by_data.setdefault(data, []).append(t)
    status, submits, distances = 0, 0, []
    pcap = folder / "can-usb.pcap"
    for t,p in packets(pcap):
        if p[11] != dev:
            raise ValueError("Capture contains a different adapter")
        if p[8] == ord("S") and p[10] == send:
            submits += 1
        if p[8] == ord("C") and p[10] == receive and p[68:72] == struct.pack("<I",0x2a1):
            status += 1
            stamps = by_data.get(p[76:84], [])
            i = bisect.bisect_left(stamps,t)
            neighbors = stamps[max(0,i-1):i+1]
            if neighbors:
                distances.append(min(abs(s-t) for s in neighbors))
    assert status and len(distances)==status
    cases = [
        ("S",send,dev,3,0x150,True), ("S",send,dev,3,0x159,True),
        ("C",send,dev,3,None,True), ("C",receive,dev,3,0x2a1,True),
        ("C",receive,dev,3,0x159,True), ("C",receive,dev,3,0x150,True),
        ("C",receive,dev,3,0x155,False), ("S",send,dev+1,3,0x159,False),
        ("S",send,dev,2,0x150,False), ("S",receive,dev,3,None,False)]
    with tempfile.TemporaryDirectory() as scratch:
        with pcap.open("rb") as fh:
            header = fh.read(24)
        src, dst = [Path(scratch) / n for n in ("input.pcap","filtered.pcap")]
        expected = []
        with src.open("wb") as fh:
            fh.write(header)
            for i,(event,ep,address,kind,cid,keep) in enumerate(cases):
                urb = bytearray(64)
                urb[8:12] = bytes([ord(event),kind,ep,address])
                if cid is not None:
                    struct.pack_into("<I",urb,36,20)
                    urb.extend(struct.pack("<IIBBBB8x", 0, cid, 8, 0, 0, 0))
                    assert gs_packet(urb)[:2] == (0,cid)
                fh.write(struct.pack("<IIII",100,i,len(urb),len(urb))+urb)
                if keep:
                    expected.append(bytes(urb))
        subprocess.run(["tcpdump","-r",str(src),"-w",str(dst),can_usb_filter(dev,send,receive)],
                       check=True, stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        assert [p for t,p in packets(dst)]==expected
    assert "0 packets dropped by kernel" in (folder / "can-usb.stderr").read_text()
    return dict(anchor_can_frames=status,identical_socketcan_payload_within_1ms=sum(d<=1e6 for d in distances),
                median_anchor_offset_ms=round(statistics.median(distances)/1e6,3),
                live_host_submissions=submits, fixture_filter_tests=len(cases),
                passive_pika_bytes=(folder/"pika.pcap").stat().st_size, capture_sha256=hashlib.sha256(pcap.read_bytes()).hexdigest())


if __name__ == "__main__":
    if sys.argv[1:2] == ["--window"]:
        print(json.dumps(command_window(*map(Path,sys.argv[2:])), indent=2))
        sys.exit(0)
    pair, idle, *sessions = map(Path,sys.argv[1:])
    tx, identity = width_targets(pair)
    print(json.dumps(dict(device=identity, incidents=[incident(p,tx) for p in sessions],
                          can_route_checks=[command_window(pair,p) for p in sessions],
                          observer=check_can_capture(idle)), indent=2, ensure_ascii=False))
