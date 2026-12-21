"""Read-only preview audit. No controller commands, device mutations or synthetic feedback."""
from stage import *
import time,datetime,math
from collections import Counter
def rows(p):
    with p.open('rb')as f:
        return [json.loads(x)for x in f if x.strip().endswith(b'}')]
def counters():
    d=Path('/sys/class/net/can0')
    return [f.read_text().strip()for f in [d/'operstate',*(d/'statistics'/k for k in ('rx_packets','tx_packets','rx_errors','tx_errors'))]]
def camera(d,role):
    data=rows(d/('camera_timing_'+role+'.jsonl'))
    seq=[x for x in data if x.get('kind')=='frame'][-300:]
    span=(seq[-1]['host_monotonic_ns']-seq[0]['host_monotonic_ns'])/1.e9
    return dict(n=len(seq),duration_s=round(span,4),fps=round((len(seq)-1)/span,2),
         frame_gap=sum(b['sequence']!=a['sequence']+1 for a,b in zip(seq,seq[1:])),
         device_gap=sum(b.get('device_frame_counter')!=a.get('device_frame_counter',0)+1 for a,b in zip(seq,seq[1:])),
         last_age_ms=round((time.monotonic_ns()-seq[-1]['host_monotonic_ns'])/1.e6,2))
def snapshot(s):
    launch=read(ROOT/'switch_private.json')
    panel=rows(ROOT/'panel_private.jsonl')
    d=WORK/'policy_runs'/next(y['log']for y in panel if y.get('log'))
    log=d.with_suffix('.jsonl')
    live=rows(log)
    before=launch['can_before']
    after=counters()
    assert live[0]['task']==ID and live[0]['event']=='preview'
    assert live[0]['policy']==read(s/REG)[ID] and live[0]['gripper_transport']['opcode']=='0x17'
    assert all(x['event'] not in ('start','start_clicked','start_confirmed') and not x.get('sent')
         and not x.get('pika_write_sent') and not x.get('pika_17_dispatch') and x.get('mode')!='execute' for x in live)
    def stats(v):
        a=sorted(v)
        return [round(a[int((len(a)-1)*q)],3) for q in (.5,.95,1.)]
    pred=[x for x in live if x.get('full') and x.get('mode')=='preview']
    meta={x['stamp']:x for x in rows(d/'inputs.jsonl') if x.get('mode_at_query')=='preview'}
    byrole={}
    for role in ('external','wrist'):
        byrole[role]={x['sequence']:x.get('device_frame_counter') for x in rows(d/('camera_timing_'+role+'.jsonl')) if x.get('kind')=='frame'}
    gaps=Counter()
    valid=[]
    for x in pred:
        if x["stamp"] not in meta:continue
        q=meta[x['stamp']];p=q['plan'];win=q['window']
        assert p['quiet_step']==2100
        assert p['pick4_model']=='JointView' and p['pick4_step']==900 and p['settle_model']=='Settle-Held'
        assert p['handoff_model']=='cal1+Move3' and p['handoff_mode']in ('base','release','opening','transfer')
        assert p['ready'] and p['history']==len(win)==len(p['state_rows'])==len(q['history'])==8
        assert q['history'][-1]==x['stamp'] and not p['missing_state_indices']
        assert all(math.isfinite(v) for v in x['p']+x['q']) and len(x['p'])==len(x['q'])==7
        assert x['pika_target_mm'] in (5,30,55) and x['pika_target_mm']==x['p'][6]
        device_issue=[]
        for k in ('external','wrist'):
            a=[fr['cameras'][k]['sequence'] for fr in win]
            assert a==list(range(a[0],a[0]+8))
            ctr=[byrole[k].get(t) for t in a]
            if any(t is None for t in ctr):device_issue.append('unknown_'+k)
            elif any(y!=u+1 for u,y in zip(ctr,ctr[1:])):device_issue.append('gap_'+k)
        gaps.update(device_issue or ['both_consecutive'])
        valid.append(x)
    assert valid
    last=valid[-1]
    gr=last['gripper_at_image']
    usb=0<=last['stamp']-gr['stamp_ns']<=60_000_000 and math.isfinite(gr['width_mm'])
    ms=[(r['mono_ns']-r['stamp'])/1e6 for r in valid]
    metrics=dict(device_counter_windows=dict(gaps),first_ms=round(ms[0],3),after_first_ms=stats(ms[1:]),
         after_first_over_100ms=sum(x>100 for x in ms[1:]),after_first_over_150ms=sum(x>150 for x in ms[1:]),
         verified_eight=len(valid),source='Quiet2100',
         handoff=dict(Counter(meta[r['stamp']]['plan']['handoff_mode'] for r in valid)),
         arm=dict(Counter(meta[r['stamp']]['plan']['arm_model'] for r in valid)),
         goals=dict(Counter(int(r['pika_target_mm'])for r in valid)),
         pipeline_p50_p95_max_ms=stats(ms),
         usb_age_p50_p95_max_ms=stats([(r['stamp']-r['gripper_at_image']['stamp_ns'])/1e6 for r in valid]),
         last_width_mm=round(gr['width_mm'],3),last_status=gr['status'],
         elapsed_s=round((last['stamp']-valid[0]['stamp'])/1e9,3),opcode=live[0]['gripper_transport']['opcode'])
    result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
          hardware_commands=0,execution_started=False,profile=ID,
          panel_sample_s=panel[-1]['elapsed'],mode=panel[-1]['mode'],panel_status=panel[-1]['status'],button=panel[-1]['button'],
          events=dict(Counter(x['event']for x in live)),script=digest(Path(__file__)),
          archive_sha=hashlib.sha256(json.dumps(live,sort_keys=True).encode()).hexdigest(),
          can_tx_delta=int(after[2])-int(before[2]),can_rx_delta=int(after[1])-int(before[1]),
          can_error_deltas=[int(a)-int(b)for a,b in zip(after[3:],before[3:])],
          selected=launch['visible'] and all(k['key']==ID for k in panel),
          manual_preserved=launch['manual']==sorted(t.split()[0]for t in launch['after']if '控制与遥操'in t or 'Joint Control'in t),
          cameras={role:camera(d,role)for role in ('external','wrist')},
          usb_online=usb,measurements=metrics,
          full_predictions=sum(bool(x.get('full') and x.get('mode')=='preview') for x in live))
    assert result['selected'] and result['manual_preserved']
    print(json.dumps(result,ensure_ascii=False))
    if '--record'in sys.argv:record(ROOT/'preview_status.json',result)
if __name__=='__main__':snapshot(Path(sys.argv[1]))
