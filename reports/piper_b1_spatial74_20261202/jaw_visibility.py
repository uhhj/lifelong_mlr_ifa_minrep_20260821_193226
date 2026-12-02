"""Match the frozen 74-demo swap outcomes to independent approach-frame jaw annotations."""
import json
from pathlib import Path
from statistics import mean, median
import sys


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def compute():
    probe = ROOT.parent / 'piper_b1_coordinate_probe_20261125'
    labels = read(probe / 'labels.json')
    index = {r['episode']: r for r in read(probe / 'target_index.json')}
    outcomes = read(ROOT / 'episode_outcomes.json')
    examples = {}
    pair_rows = {}
    for row in outcomes['swaps']:
        if row['view'] != 'overhead':
            continue
        pair = tuple(row['pair'])
        assert {row['recipient'],row['donor']} == set(pair)
        pair_rows.setdefault(pair, []).append(row)
        for ep in pair:
            r = index[ep]
            key = f"{r['index']:02d}_approach"
            assert not r['train'] and (key in labels['jaw']) != (key in labels['excluded'])
            examples[ep] = dict(index=r['index'], frame=r['frames']['approach'], label=key in labels['jaw'])
    assert len(examples)==32 and len(pair_rows)==16
    details = []
    for pair, rows in pair_rows.items():
        assert len({r['recipient'] for r in rows})==len(rows)==2
        result = dict(pair=pair, label_count=sum(examples[e]['label'] for e in pair))
        for key in ('wood_shift_mm','relative_shift_mm','spatial'):
            result[key] = mean([r[key] for r in rows])
        details.append(result)
    def stats(rows):
        if not rows:
            return dict(pairs=0)
        return dict(pairs=len(rows), action_over_1_mm=sum(r['spatial']>1 for r in rows),
                    action_under_minus_1_mm=sum(r['spatial']< -1 for r in rows),
                    action_median_mm=round(median(r['spatial'] for r in rows),4),
                    wood_shift_positive=sum(r['wood_shift_mm']>0 for r in rows),
                    wood_shift_median_mm=round(median(r['wood_shift_mm'] for r in rows),4),
                    relative_shift_positive=sum(r['relative_shift_mm']>0 for r in rows),
                    relative_shift_median_mm=round(median(r['relative_shift_mm'] for r in rows),4))
    groups = {'both_annotated': stats([r for r in details if r['label_count']==2]),
              'one_or_both_unscored': stats([r for r in details if r['label_count']<2])}
    summary=dict(episodes=len(examples), jaw_annotated=sum(r['label'] for r in examples.values()),
                 all_pairs=stats(details), groups=groups)
    return json.loads(json.dumps(dict(summary=summary,frames=examples,pairs=details),allow_nan=False))


if __name__=='__main__':
    result=compute()
    path=ROOT/'jaw_visibility.json'
    if sys.argv[1:]==['save']:
        path.write_bytes((json.dumps(result,indent=2,allow_nan=False)+'\n').encode('utf-8'))
    else:
        assert result==read(path)
    print(json.dumps(result['summary'],indent=2))
