"""Independently check decisions, row-coordinate conventions, and train-window indices."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys

def expand(v):
    return {i for a,b in v for i in range(a,b+1)}

def read(path):
    return json.loads(path.read_bytes())

def verify(folder,recordings=None):
    rows=read(folder/'episode_audit.json')
    candidates=read(folder/'train_candidates.json')
    assert len(rows)==108 and len(set(v['episode'] for v in rows))==108
    assert [v['episode'] for v in rows]==sorted((v['episode'] for v in rows),reverse=True)
    assert [x['id'] for x in candidates]==[r['episode'] for r in rows if r['decision']=='accepted']
    training={v['id']:v for v in candidates}
    counts=Counter()
    groups={}
    for k,r in enumerate(rows,1):
        assert r['reverse_rank']==k and r['group']==('多摆位' if k<=29 else '纠偏' if k<=49 else '密集摆位')
        n=r['raw_pairs'];lo,hi=r['suggested_task_rows_inclusive']
        ma=r['mask'];m=ma['ranges'];covered=expand(m['valid_pairs'])
        gap=expand(m['gap_after']);quiet=expand(m['quiet']);inv=expand(m['invalid_target_all'])
        assert n-len(inv)==r['valid_targets']==r['can']['verified_targets']
        assert r['can']['verified_feedback']==n and r['can']['matches'] and r['decoded_both_views']
        assert covered == set(range(lo,hi+1)) and not inv & covered
        assert expand(m['trim_head'])==set(range(lo))
        assert expand(m['trim_tail'])==set(range(hi+1,n))
        assert len(inv)==0 or inv==set(range(len(inv)))
        if recordings:
            ep=recordings/r['episode']
            meta=ep/'episode_summary.json';side=ep/'alignment.jsonl'
            assert hashlib.sha256(meta.read_bytes()).hexdigest()==r['source_hashes']['summary_sha256']
            raw=side.read_bytes();assert hashlib.sha256(raw).hexdigest()==r['source_hashes']['alignment_sha256']
            native=[json.loads(s) for s in raw.splitlines() if s]
            assert len(native)==n and read(meta)['task']=='B1' and read(meta)['outcome']=='success'
            assert {i for i,z in enumerate(native) if z['target'] is None}==inv
            native_gaps=set()
            for i,(a,b) in enumerate(zip(native,native[1:])):
                if b['sample_monotonic_ns']-a['sample_monotonic_ns']>50000000 or any(
                    b['cameras'][v]['sequence']-a['cameras'][v]['sequence']!=1 for v in ('overhead','wrist')):
                    native_gaps.add(i)
            assert native_gaps==gap
        expected={i for i in range(lo,hi-6) if i not in quiet and not gap.intersection(range(i,i+7))}
        strict={i for i in expected if i>=lo+7 and not gap.intersection(range(i-7,i))}
        assert expand(m['forward8'])==expected and expand(m['strict8x8'])==strict
        flags=[z['left'] for z in r['gaps_over_80ms'] if lo<=z['left']<hi]
        assert r['retained_long_gap_left']==flags
        assert (r['decision']=='defer')==bool(flags) and all(z['ms']>80 for z in r['gaps_over_80ms'])
        g=groups.setdefault(r['group'],Counter())
        g['reviewed']+=1;counts['raw']+=n;counts['missing']+=len(inv)
        counts['head']+=lo;counts['tail']+=n-1-hi
        if r['decision']=='accepted':
            ci=training[r['episode']]
            assert [lo,hi]==r['training_rows_inclusive']==ci['source_rows_inclusive']
            assert expand(ci['valid_8x8_anchors'])==strict and expand(ci['valid_forward8_anchors'])==expected
            g['admitted']+=1;g['retained_frames']+=len(covered);g['ordinary_windows']+=len(strict)
            anchor=ci['optional_startup_anchor']
            if anchor is not None:
                assert anchor==lo>=7 and hi>=lo+7 and not gap.intersection(range(lo-7,lo+7))
                assert set(range(lo-7,lo))<=inv
                g['startup_windows']+=1
        else:
            assert r['training_rows_inclusive'] is None
    assert counts==dict(raw=24081,missing=789,head=993,tail=249)
    assert sum(g['admitted'] for g in groups.values())==96
    assert sum(g['retained_frames'] for g in groups.values())==20535
    assert sum(g['ordinary_windows'] for g in groups.values())==17612
    return dict(totals=dict(counts),groups=groups,source_rechecked=recordings is not None)

if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
    rec=Path(sys.argv[2]) if len(sys.argv)>2 else None
    print(json.dumps(verify(folder,rec),ensure_ascii=False))
