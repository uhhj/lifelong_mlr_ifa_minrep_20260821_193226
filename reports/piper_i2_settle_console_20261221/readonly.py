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
    result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
          hardware_commands=0,execution_started=False,profile=ID,
          mode=panel[-1]['mode'],panel_status=panel[-1]['status'],button=panel[-1]['button'],
          events=dict(Counter(x['event']for x in live)),script=digest(Path(__file__)),
          archive_sha=hashlib.sha256(json.dumps(live,sort_keys=True).encode()).hexdigest(),
          can_tx_delta=int(after[2])-int(before[2]),can_rx_delta=int(after[1])-int(before[1]),
          can_error_deltas=[int(a)-int(b)for a,b in zip(after[3:],before[3:])],
          selected=launch['visible'] and all(k['key']==ID for k in panel),
          manual_preserved=launch['manual']==sorted(t.split()[0]for t in launch['after']if '控制与遥操'in t or 'Joint Control'in t),
          cameras={role:camera(d,role)for role in ('external','wrist')},
          usb_online=any('夹爪 USB 在线'in k['status']for k in panel),
          full_predictions=sum(bool(x.get('full') and x.get('mode')=='preview') for x in live))
    assert result['selected'] and result['manual_preserved']
    print(json.dumps(result,ensure_ascii=False))
    if '--record'in sys.argv:record(ROOT/'preview_status.json',result)
if __name__=='__main__':snapshot(Path(sys.argv[1]))
