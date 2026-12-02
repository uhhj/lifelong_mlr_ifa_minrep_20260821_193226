"""Summarize a bounded read-only log snapshot. Use existing files only."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import time


def rows(path):
    with path.open('rb') as stream:
        for line in stream:
            if not line.endswith(b'\n'):
                break
            yield json.loads(line)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(station, run):
    key = 'B1-ode74-relative-20261202'
    header = next(rows(run))
    assert header['event'] == 'preview' and header['task'] == key
    profile = json.loads((station / 'profiles.json').read_bytes())[key]
    assert header['policy'] == profile
    capture = run.parent / header['capture_dir']
    events = list(rows(run))
    archive = list(rows(capture / 'inputs.jsonl'))
    planned = {}
    for r in archive:
        trace = r.get('plan', {})
        position = trace.get('alignment', {}).get('relative_position')
        if position and r['mode_at_query'] == 'preview' and trace.get('ready'):
            planned[trace['chunk_stamp']] = (r, position)
    records = list(planned.values())[-20:]
    fields = ('far_offset_mm', 'eighth_step_far_mm', 'eighth_step_distance_reduction_mm')
    synchronized = {}
    if records:
        for name in fields:
            values = [p[name] for _, p in records]
            synchronized[name] = dict(min=min(values), median=median(values), max=max(values),
                                      positive=sum(v > 0 for v in values))
        synchronized['camera_skew_max_ms'] = max(r['skew_ns'] for r, _ in records) / 1e6
        synchronized['feedback_offset_abs_max_ms'] = max(abs(v-r['stamp']) for r, _ in records
                                                          for v in r['feedback_ns'].values()) / 1e6
        synchronized['all_images_present'] = all((capture / path).is_file() for r, _ in records
                                                 for path in r['images'].values())
        synchronized['latest_age_s'] = (time.monotonic_ns()-records[-1][0]['stamp']) / 1e9
    image = capture / 'preview.jpg'
    receipt = json.loads((Path(__file__).parent / 'relative_installation.json').read_bytes())
    matched = all(digest(station / name) == expected for name, expected in receipt['installed'].items())
    report = dict(observed=datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds'),
                  session=run.stem, profile=key, version=profile['version'], bundle_sha256=profile['sha256'],
                  installed_files_match_receipt=matched, end_mode=header['end_mode'],
                  preview_image_age_s=time.time()-image.stat().st_mtime if image.exists() else None,
                  archived_frames=len(archive), distinct_preview_plans=len(planned), recent_plans=len(records),
                  events=dict(Counter(r['event'] for r in events)), observed_sends=sum('sent' in r for r in events),
                  recent=synchronized)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    Path(sys.argv[3]).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
