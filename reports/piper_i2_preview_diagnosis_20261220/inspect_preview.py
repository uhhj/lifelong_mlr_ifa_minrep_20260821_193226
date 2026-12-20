"""Read-only audit of four I2 preview openings. Only summaries and source digests are exported."""
import json, time, hashlib, statistics, sys
from pathlib import Path
KEY='I2-MLR-IFA-E15-A23-20261218'
NAMES=['133327','133338','133403','133503']


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows_until(path,key,cut=None):
    h=hashlib.sha256()
    rows=[]
    with path.open('rb') as f:
        for line in f:
            if not line.endswith(b'\n'):break
            r=json.loads(line)
            if cut is not None and r.get(key,0)>cut:break
            h.update(line)
            rows.append(r)
    return rows,h.hexdigest()


def ms(t):
    return round(t/1e6,4)


def stats(v):
    x=sorted(v)
    return [ms(z) for z in (min(x),statistics.median(x),x[int(.95*len(x))],max(x))]


def frames(folder,role,first,cut):
    seq,h=rows_until(folder/('camera_timing_'+role+'.jsonl'),'host_monotonic_ns',cut)
    seq=[x for x in seq if x.get('kind')=='frame']
    assert seq and seq[-1]['host_monotonic_ns']>cut-500000000
    parts=[(b['host_monotonic_ns']-a['host_monotonic_ns'],b)
           for a,b in zip(seq,seq[1:])]
    early=[p for p in parts if p[1]['host_monotonic_ns']<=first]
    later=[p for p in parts if p[1]['host_monotonic_ns']>first+1000000000]
    longest,rec=max(early,key=lambda x:x[0])
    assert rec['metadata_status']=='ok'
    return dict(prefix_sha=h,max_before_ms=ms(longest),
        max_before_usb_to_host_ms=ms(rec['host_monotonic_ns']-rec['usb_packet_host_ns']),
        before_over50=sum(v>50000000 for v,r in early),after_over50=sum(v>50000000 for v,r in later),
        later_intervals=len(later),later_ms=stats([v for v,r in later]))


def gap_report(folder,preds,first,cut):
    cameras={}
    for role in ('external','wrist'):
        r,_=rows_until(folder/('camera_timing_'+role+'.jsonl'),'host_monotonic_ns',cut)
        cameras[role]={x['sequence']:x for x in r if x.get('kind')=='frame'}
    a,b=max(zip(preds,preds[1:]),key=lambda pair:pair[1]['mono_ns']-pair[0]['mono_ns'])
    sub,h=rows_until(folder/'inputs.jsonl','stamp',b['stamp'])
    between=[x for x in sub if a['stamp']<x['stamp']<b['stamp']]
    assert between and all(not x['plan']['ready'] for x in between)
    skew=[];gap=[];pairs=set()
    for row in between:
        oldest=row['window'][0]
        pair=tuple(oldest['cameras'][k]['sequence']-1 for k in cameras)
        pairs.add(pair)
        l,r=[cameras[k][v]['host_monotonic_ns'] for k,v in zip(cameras,pair)]
        skew.append(abs(l-r))
        gap.append(oldest['stamp']-max(l,r))
    return dict(input_prefix_sha=h,begin_after_first_ms=ms(a['mono_ns']-first),
        interruption_ms=ms(b['mono_ns']-a['mono_ns']),short_windows=len(between),
        min_frames=min(len(x['window'])for x in between),max_frames=max(len(x['window'])for x in between),
        distinct_predecessors=len(pairs),over_20ms=sum(v>20000000 for v in skew),
        skew_ms=stats(skew),predecessor_gap_ms=stats(gap))


def audit(station,logs,offset):
    entries=[]
    for i,tag in enumerate(NAMES):
        path,=logs.glob('20261220_'+tag+'_*_'+KEY+'.jsonl')
        cut=None
        if i==3:
            with path.open('rb') as f:
                first=next(x['mono_ns'] for x in map(json.loads,f) if x.get('event')=='prediction')
            cut=first+180000000000
        ev,h=rows_until(path,'mono_ns',cut)
        header=ev[0]
        assert header['task']==KEY and header['event']=='preview'
        assert not any(z.get('sent') or z.get('pika_write_sent') for z in ev)
        assert all(z['event'] in ('preview','prediction','end')for z in ev)
        t=header['mono_ns']
        item=dict(time=tag,header_wait_ms=ms(header['wall_ns']-offset-t),summary_sha=h,
                  elapsed_ms=ms(ev[-1]['mono_ns']-t),commands=0,predictions=0)
        folder=path.with_suffix('')
        if i<3:
            assert len(ev)==2 and ev[-1]['event']=='end'
            item['reason']=ev[-1]['detail']
            assert (folder/'inputs.jsonl').stat().st_size==0
        else:
            preds=ev[1:]
            assert preds[-1]['mono_ns']>cut-500000000
            assert all(r['event']=='prediction' and r['mode']=='preview' and r['full'] for r in preds)
            later=[r for r in preds if r['mono_ns']>=first+1000000000]
            lat=stats([r['mono_ns']-r['stamp'] for r in later])
            gaps=stats([b['mono_ns']-a['mono_ns'] for a,b in zip(later,later[1:])])
            item.update(gap=gap_report(folder,preds,first,cut),predictions=len(preds),first_ms=ms(first-t),first_frame_ms=ms(preds[0]['stamp']-t),
                measured_seconds=180,after_one_second=len(later),latency_ms=lat,interval_ms=gaps,
                cameras={role:frames(folder,role,first,cut)for role in ('external','wrist')})
        entries.append(item)
    sources={p:digest(station/p)for p in ('agilex_arm.py','runner.py','ready_predictor.py',
                 'profiles.json','i1_schedule.py','i2_m5_motion.py','i2_m6_motion.py','i1_native_can.py')}
    return dict(sources=sources,date='2026-12-20',task=KEY,quantiles=['min','median','p95','max'],sessions=entries)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3])),ensure_ascii=False))
