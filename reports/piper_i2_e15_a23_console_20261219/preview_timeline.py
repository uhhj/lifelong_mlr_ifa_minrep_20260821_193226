"""Read-only timeline summary for one subsequent on-site preview. Never opens a device."""
from pathlib import Path
import json,sys,hashlib,statistics
from collections import Counter

KEY='I2-MLR-IFA-E15-A23-20261218'

def rows(p):
    return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]

def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def metric(ns):
    x=sorted(ns)
    return [round(float(v)/1e6,4) for v in (min(x),statistics.median(x),x[int(.95*len(x))],max(x))]

def inspect(path):
    assert __debug__ and path.name.startswith('20261219_145546_') and path.name.endswith(KEY+'.jsonl')
    q=path.with_suffix('')/'inputs.jsonl'
    logs=rows(path)
    assert logs[0]['task']==KEY and logs[-1]['outcome']=='preview'
    assert not any(x.get('sent') or x.get('pika_write_sent') for x in logs)
    inputs=rows(q)
    good=[x for x in logs if x['event']=='prediction']
    d={z['stamp']:z for z in inputs}
    assert len(d)==len(inputs) and all(x['stamp']in d and x['mode']=='preview' and x['full'] for x in good)
    assert all(len(x['q'])==len(x['p'])==7 and len(d[x['stamp']]['window'])==8 for x in good)
    assert all(d[x['stamp']]['plan']['policy_stage']=='MLR+IFA I2 A23' for x in good)
    assert all(d[x['stamp']]['plan']['ready']and not d[x['stamp']]['plan']['missing_state_indices'] for x in good)
    summary=[]
    for i,entry in enumerate(logs):
        if entry['event']!='start_confirmed':continue
        t=entry['mono_ns']
        after=next(z for z in good if z['stamp']>=t)
        pred=d[after['stamp']]['predicted_ns']
        stamp=after['stamp']
        arrived=after['mono_ns']
        reject=next(z for z in logs[i+1:] if z['event']=='start_rejected')
        ended=reject['mono_ns']
        why=reject['detail']
        assert why in ('150 ms 内未收到确认后的新鲜预测，本次启动已取消','现场确认已过期，本次启动已取消')
        ms=lambda a:round(a/1e6,4)
        summary.append(dict(first_image_ms=ms(stamp-t),image_to_prediction_ms=ms(pred-stamp),
                      prediction_to_receiver_ms=ms(arrived-pred),arrival_ms=ms(arrived-t),
                      reject_ms=ms(ended-t),reason=why,arrived_before_deadline=bool(arrived<t+150000000)))
    a=[x['mono_ns']-x['stamp'] for x in good]
    b=[d[x['stamp']]['predicted_ns']-x['stamp'] for x in good]
    c=[x['mono_ns']-d[x['stamp']]['predicted_ns'] for x in good]
    e=[x['mono_ns']-p['mono_ns'] for p,x in zip(good,good[1:])]
    assert len(summary)==3 and len(good)==193
    return dict(date_local='2026-12-19 14:55:46',profile=KEY,source=sha(Path(__file__)),log=sha(path),inputs=sha(q),
            preview_only=True,events=dict(Counter(z['event'] for z in logs)),outcome=logs[-1]['outcome'],
            packet_writes=0,full_predictions=len(good),window_count=len(inputs),partial=[len(v['history'])for v in inputs if not v['plan']['ready']],
            targets=[sum(z['pika_target_mm']==n for z in good)for n in [5,30,55]],quantiles=['min','median','p95','max'],
            frame_to_receive=metric(a),frame_to_prediction=metric(b),prediction_to_receive=metric(c),
            prediction_interval=metric(e),attempts=summary)

if __name__=='__main__':
    print(json.dumps(inspect(Path(sys.argv[1])),ensure_ascii=False))
