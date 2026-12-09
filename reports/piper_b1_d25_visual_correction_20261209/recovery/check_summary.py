"""Regroup the event replay and verify episode boundaries and published counts."""
import json, sys
from collections import Counter
from pathlib import Path

def check(p):
    report=json.loads(p.read_bytes())
    episodes=report['episodes']
    assert {r['reverse_rank'] for r in episodes}=={103,66,59,42,34,29,21,16}
    events=[e for r in episodes for e in r['events']]
    rows=[w for e in events for w in e['windows']]
    score=[w for w in rows if w['recovery_comparable']]
    totals=report['totals']
    assert len(events)==totals['events'] and len(rows)==totals['windows']
    assert len(score)==totals['comparable_windows']
    assert dict(Counter(w['relative_amplitude'] for w in score))==totals['relative_amplitude']
    assert all(w['feedback_radial_improvement_mm']>=2 and w['expert_projection_mm']>1 for w in score)
    assert all(e['excursion_mm']>=5 and e['observed_return_mm']>=5 for e in events)
    for r in episodes:
        ordered=[]
        for e in r['events']:
            assert e['onset']<e['peak']<=e['confirmed']<=e['end']<=r['close']
            for w in e['windows']:
                assert w['row']+7<=r['close']
                assert w['raw_row']==w['row']+r['retained_original_row0']
                ordered.append(w['row'])
            assert not ordered or max(ordered)+7<=e['next_onset_or_segment_end']
        ordered.sort()
        assert all(b-a>=8 for a,b in zip(ordered,ordered[1:]))
    for x in report['peak_anchor_shift_frames'].values():
        assert x['windows']==len(x['details'])==sum(x['directions'].values())
    print(json.dumps(dict(counts=totals,shift={k:{key:level[key] for key in ('covered_events','windows','directions','amplitudes','overshot')} for k,level in report['peak_anchor_shift_frames'].items()}),indent=1))

if __name__=='__main__':
    check(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('events.json'))
