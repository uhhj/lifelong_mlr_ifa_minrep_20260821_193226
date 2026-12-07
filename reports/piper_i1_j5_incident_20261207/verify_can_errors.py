"""Summarize Linux SocketCAN errors near the 2026-12-07 J5 incident."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import struct


ZONE = timezone(timedelta(hours=8))
RECORD = struct.Struct('<QQIBBH8s')
ERROR_FLAG = 0x20000000
CLASS_MASK = 0x1fffffff


def at(clock):
    ts = datetime.fromisoformat('2026-12-07T'+clock).replace(tzinfo=ZONE)
    return int(ts.timestamp())*10**9 + ts.microsecond*1000


def stamp(ns):
    seconds, rem = divmod(ns,10**9)
    return datetime.fromtimestamp(seconds,ZONE).replace(microsecond=rem//1000).isoformat(timespec='milliseconds')


def archived(folder, begin, end):
    for path in sorted(folder.glob('frames-*.bin')):
        with path.open('rb') as stream:
            size = path.stat().st_size // RECORD.size * RECORD.size
            if not size or RECORD.unpack(stream.read(RECORD.size))[0] > end:
                continue
            stream.seek(size-RECORD.size)
            if RECORD.unpack(stream.read(RECORD.size))[0] < begin:
                continue
            stream.seek(0)
            for ns, _, cid, port, length, flags, data in RECORD.iter_unpack(stream.read(size)):
                if begin <= ns <= end and port == 0:
                    yield ns,cid,length,flags,data


def preview_events(logs):
    sessions = []
    for path in sorted(logs.glob('20261207_13*_I1-ode50-*-20261207.jsonl')):
        begin = None
        end = None
        with path.open('rb') as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if item.get('event') == 'preview':
                    begin = item
                if item.get('event') == 'end':
                    end = item
        if begin and at('13:05:00') <= begin['wall_ns'] <= at('13:20:00'):
            end_ns = None if not end else begin['wall_ns'] + end['mono_ns'] - begin['mono_ns']
            sessions.append((begin['wall_ns'],end_ns,str(end['detail']) if end else None))
    return sessions


def analyze(archive, logs):
    sessions = preview_events(logs)
    first_joint = None
    last_joint = None
    event_counts = Counter()
    signatures = defaultdict(Counter)
    classes = defaultdict(Counter)
    error_spans = {}
    errors = []
    later_errors = []
    before = at('13:14:09.943')
    near_event = at('13:17:48'),at('13:17:54')
    for ns,cid,length,flags,data in archived(archive,at('13:05:00'),at('13:24:02')):
        if cid & ERROR_FLAG:
            category = 'early' if ns < before else 'later'
            if category not in error_spans:
                error_spans[category] = [ns,ns]
            error_spans[category][1] = ns
            mask = cid & CLASS_MASK
            classes[category][f'{mask:#05x}'] += 1
            signatures[category][f'{mask:#05x}/{data[:6].hex()}'] += 1
            errors.append(ns)
            if category == 'later':
                later_errors.append(dict(at=stamp(ns),can_error_class=f'{mask:#05x}',
                                         controller_byte=data[1],protocol_type=data[2],
                                         protocol_location=data[3],transceiver_byte=data[4],
                                         counters=[data[6],data[7]] if mask&0x200 else None))
        if cid == 0x2a7 and length == 8 and not flags & 4:
            first_joint = ns if first_joint is None else first_joint
            last_joint = ns
        if near_event[0] <= ns <= near_event[1]:
            if cid & ERROR_FLAG:
                event_counts['error'] += 1
            elif cid in (0x2a7,0x255,0x265,0x157) and length == 8:
                event_counts[f'{cid:#x}'] += 1

    errors.sort()
    previews = []
    for start, end, detail in sessions:
        evidence = dict(start=stamp(start))
        if end is not None:
            evidence.update(end=stamp(end),detail=detail)
            index = bisect_left(errors,end)
            neighbors = errors[max(index-1,0):index+1]
            if neighbors:
                closest = min(neighbors,key=lambda error:abs(end-error))
                evidence.update(nearest_archived_error=stamp(closest),
                                nearest_archived_error_offset_ms=round((closest-end)/1e6,3))
        previews.append(evidence)
    return dict(error_classes=classes,
                error_signatures_excluding_counters={k:v.most_common(12) for k,v in signatures.items()},
                error_spans={k:[stamp(a),stamp(b)] for k,(a,b) in error_spans.items()},
                later_errors=later_errors,
                joint_feedback_edges=[stamp(first_joint),stamp(last_joint)] if first_joint is not None else [],
                incident_window=[stamp(ns) for ns in near_event],
                incident_window_counts={key:event_counts[key] for key in ('error','0x2a7','0x255','0x265','0x157')},
                previews=previews)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive',type=Path)
    cli.add_argument('policy_logs',type=Path)
    args = cli.parse_args()
    print(json.dumps(analyze(args.archive,args.policy_logs),ensure_ascii=False))


if __name__ == '__main__':
    main()
