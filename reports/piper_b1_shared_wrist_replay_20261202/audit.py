"""Recompute the comparisons on the same right-finger windows from the saved outcomes."""
import json
from collections import Counter
from pathlib import Path
from statistics import median


def metric(windows):
    if not windows:
        return None
    result={}
    for name in ('old','new'):
        values=[p[name]['limited'] for p in windows]
        result[name]={'median_mm':median(values),'right':sum(v>.1 for v in values),
                      'reverse':sum(v<-.1 for v in values),'small':sum(abs(v)<=.1 for v in values)}
    result['paired_gain_mm']=median(p['new']['limited']-p['old']['limited'] for p in windows)
    result['new_decisions']=dict(Counter(p['mode'] for p in windows))
    return result


def summarize(outcomes,guards):
    scores=[];pooled=[]
    prior=json.loads((Path(__file__).resolve().parent.parent/'piper_b1_relative_field_three_20261202/outcomes.json').read_bytes())
    for i,(r,old) in enumerate(zip(outcomes,prior,strict=True)):
        assert r['log_sha256']==old['source_sha256']['main'] and r['input_sha256']==old['source_sha256']['inputs']
        assert r['dispatched']==old['n'] and r['logged_close_intents']==old['intent']
        assert r['original_closes']==[] and r['closes']==[]
        assert r['anchors_span_mm']==0 and r['chased_disagreements']==0
        win=r['windows']; assert len(win)==22 and all(b['j']-a['j']>=8 for a,b in zip(win,win[1:]))
        assert all(p['parity']<.02 for p in win)
        chosen=[p for p in win if p['z']<=40 and p['right_label']]
        assert all(not p['uncertain'] for p in chosen)
        assert all(p[n]['steps']==8 for p in chosen for n in ('old','new'))
        scores.append(dict(session=r['id'],scored=len(chosen),right_finger=metric(chosen),
                 full_position_frames=r['full_evidence'],rejected_raw_disagreements=r['large_raw_disagreements'],
                 gate_ready_frames=r['aligned_frames'],virtual_close_events=len(r['closes']),
                 guard_interruptions={n:sum(w[n]['fault'] is not None for w in win) for n in ('old','new')},
                 modes_all_windows=dict(Counter(w['mode'] for w in win)),hand_interval=r['hand_interval']))
        pooled.extend(chosen)
    assert [s['scored'] for s in scores]==[16,16,0]
    assert sum(r['dispatched'] for r in outcomes)==564
    assert guards['grasp_positive_on_third_frame'] and guards['edge_only_blocked'] and guards['height_control_passed']
    assert (guards['pika_recheck_ms'],guards['fresh_ms'],guards['watchdog_ms'])==(25,100,500)
    return dict(sessions=scores,pooled=metric(pooled),max_original_parity_mm=max(p['parity'] for r in outcomes for p in r['windows']))


if __name__=='__main__':
    directory=Path(__file__).resolve().parent
    read=lambda name:json.loads((directory/name).read_bytes())
    result=summarize(read('outcomes.json'),read('guard_checks.json'))
    print(json.dumps(result,ensure_ascii=False,indent=2))
