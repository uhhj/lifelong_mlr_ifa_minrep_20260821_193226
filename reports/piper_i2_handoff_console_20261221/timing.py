"""Recompute a fixed prefix of preview timestamps. Reads the existing local archive only."""
import json
from pathlib import Path
from stage import WORK, ROOT, ID, digest
from readonly import rows
import sys


def duration(log, limit):
    data=[]
    for r in rows(log):
        assert not r.get('sent') and not r.get('pika_write_sent') and r.get('mode')!='execute'
        assert r.get('event') in ('preview','prediction')
        if r['event']=='preview':
            assert r['task']==ID
        if r.get('full') and r.get('mode')=='preview':
            data.append(r)
            if len(data)==limit:
                break
    assert len(data)==limit
    meta={r['stamp']:r for r in rows(log.with_suffix('')/'inputs.jsonl') if r.get('mode_at_query')=='preview'}
    def ms(vals):
        v=sorted(vals)
        return [round(v[int((len(v)-1)*q)]/1.e6,4)for q in (.5,.95,.99,1.)]
    marks=[];slow=[]
    for i,r in enumerate(data):
        stamp=r['stamp']
        p=meta[stamp]
        assert r['p']==p['p'] and p['plan']['handoff_model']=='cal1+Move3'
        before=p['predicted_ns']-stamp
        after=r['mono_ns']-p['predicted_ns']
        diff=r['mono_ns']-stamp
        assert diff==before+after and min(before,after)>=0
        if i and diff>1.e8:
            slow.append(dict(window=i,age_s=round((stamp-data[0]['stamp'])/1e9,3),
                             to_prediction_ms=round(before/1e6,3),after_prediction_ms=round(after/1e6,3),
                             total_ms=round(diff/1e6,3)))
        marks.append((before,after,diff))
    return dict(n=limit,script=digest(Path(__file__)),stats=['median','p95','p99','max'],
                first_ms=[round(u/1.e6,3)for u in marks[0]],
                ms_after_first={k:ms(pair)for k,pair in zip(('to_prediction','after_prediction','total'),zip(*marks[1:]))},
                over100=slow,over150=sum(int(u[-1]>150000000)for u in marks[1:]),
                scope='Input stamp to predicted_ns, then archived prediction to preview processing; no execution.')
if __name__=='__main__':
    k=next(row['log'] for row in rows(ROOT/'panel_private.jsonl')if row.get('log'))
    print(json.dumps(duration((WORK/'policy_runs'/k).with_suffix('.jsonl'),int(sys.argv[1]))))
