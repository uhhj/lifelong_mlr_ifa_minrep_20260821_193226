"""Read-only inventory. Only closed, preview-only B1 image folders qualify for review."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

def inventory(root):
    result = []
    for folder in sorted(root.iterdir()):
        if not folder.name[:8].isdigit() or not folder.is_dir() or folder.is_symlink():
            continue
        log = folder.with_suffix('.jsonl')
        events, modes, outcomes, formats = Counter(), Counter(), Counter(), Counter()
        matches = False
        malformed = 0
        writes = 0
        if log.is_file():
            with log.open('rb') as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        malformed += 1
                        continue
                    kind = row.get('event','unknown')
                    events[kind] += 1
                    if kind == 'preview':
                        matches = Path(row.get('capture_dir') or '').name == folder.name
                    if kind == 'prediction':
                        modes[row.get('mode','unknown')] += 1
                    if kind == 'end':
                        outcomes[row.get('outcome','unknown')] += 1
                    if row.get('sent_ids') or row.get('pika_write_sent'):
                        writes += 1
        size = bmp = 0
        linked = 0
        for parent, dirs, files in os.walk(folder):
            for name in files:
                path = Path(parent) / name
                st = path.lstat()
                if st.st_nlink != 1 or path.is_symlink():
                    linked += 1
                    continue
                size += st.st_blocks * 512
                formats[path.suffix] += 1
                if path.suffix == '.bmp':
                    bmp += st.st_blocks * 512
        candidate = (matches and '_B1-' in folder.name and not (writes or linked or malformed)
                     and set(events) <= {'preview','prediction','end','b1_height_preview'} and events['preview'] == 1
                     and set(modes) == {'preview'} and outcomes == {'preview':1}
                     and bmp > 0)
        result.append(dict(session=folder.name, allocated_bytes=size, bmp_bytes=bmp, events=events, modes=modes,
                           outcomes=outcomes, writes=writes, malformed=malformed, linked=linked,
                           formats=formats, matches=matches, candidate=candidate))
    return result

if __name__ == '__main__':
    print(json.dumps(inventory(Path(sys.argv[1]))))
