"""Count saved B1 episodes for the December 9 recording session."""
import json
from collections import Counter
from pathlib import Path


def count_recordings(root):
    groups = {}
    for path in sorted(root.glob('20261209_*')):
        summary = path / 'episode_summary.json'
        if not summary.is_file():
            continue
        meta = json.loads(summary.read_bytes())
        if meta.get('task') != 'B1':
            continue
        group = groups.setdefault(meta['outcome'], Counter())
        group['episodes'] += 1
        group['frames'] += meta['pairs']
        group['all_targets_valid'] += int(meta['valid_targets'] == meta['pairs'])
        group['all_feedback_valid'] += int(meta['valid_feedback'] == meta['pairs'])
        alignment = path / 'alignment.jsonl'
        with alignment.open('rb') as rows:
            n = sum(1 for row in rows if row.strip())
        group['row_count_verified'] += int(n == meta['pairs'] and n > 0 and (path / meta['episode']).is_dir())
    return groups


if __name__ == '__main__':
    import sys
    print(json.dumps(count_recordings(Path(sys.argv[1]))))
