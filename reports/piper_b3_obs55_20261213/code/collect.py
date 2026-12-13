"""Read back installed files and independently summarize the preview archive."""
from datetime import datetime
from prepare import KEY, OTHER, VERIFY, PROFILES, BROKER, digest, read
import json
import struct
import sys


def audit(station,work):
    s=read(work/'setup.json')
    ins=read(work/'installed.json')
    for name,h in {**ins['installed'],**s['preserved']}.items():
        assert digest(station/name)==h
    before=read(work/'before'/PROFILES)
    cat=read(station/PROFILES)
    assert before[KEY]['gripper_open_mm']==70
    before[KEY]['gripper_open_mm']=55
    assert cat==before and len(cat)==17 and cat[OTHER]['gripper_open_mm']==70
    assert cat[KEY]['gripper_close_mm']==30 and cat[KEY]['gripper_transport']=='pika_usb17'
    assert not cat[KEY].get('gripper_close_below_feedback')
    packet=f"    55: struct.pack('<Bf2s', 0x17, {s['rad']!r}, b'\\r\\n'),\n"
    assert (station/BROKER).read_text().replace(packet,'')==(work/'before'/BROKER).read_text()
    sys.path.insert(0,str(station))
    from pika_usb17 import POSITION
    serial=read(work/'pty_check.json')
    assert set(POSITION)=={15,30,50,55,60,70}
    for k,wire in POSITION.items():
        r=serial['packets'][str(k)]
        assert wire.hex()==r['hex'] and wire[0]==0x17 and abs(r['width_mm']-k)<.02
    assert struct.unpack('<Bf2s',POSITION[55])[1]==s['rad']
    ui=json.loads((work/'idle.log').read_text().splitlines()[0])
    assert ui['mode']=='idle' and ui['shown'] and ui['selected']==KEY
    assert '55 mm 张开' in ui['options'][1]['detail'] and '70 mm 张开' in ui['options'][0]['detail']
    v=read(station/VERIFY)
    assert v['intent_target_mm']==[55,30,30,55] and v['sha256']==cat[KEY]['sha256']
    live=read(work/'live_OBS.json')
    log=station.parent/'policy_runs'/live.pop('log')
    source=log.with_suffix('')/'inputs.jsonl'
    rows=[json.loads(x) for x in source.read_bytes().splitlines()]
    ev=[json.loads(x) for x in log.read_bytes().splitlines()]
    assert ev[0]['event']=='preview' and ev[0]['task']==KEY and ev[-1]['outcome']=='preview'
    assert not any(e.get('sent') or e.get('sent_ids') or e.get('pika_write_sent')
                   or e['event'] in ('start','start_clicked','start_confirmed') for e in ev)
    assert all(x['mode_at_query']=='preview' for x in rows)
    assert live['tx']==live['usb_position_writes']==live['exec_events']==0 and live['rx']>0
    assert live['transport']['opcode']=='0x17'
    assert [live['binary'][k] for k in ['close_mm','midpoint_mm','open_mm']]==[30,50.,55]
    full=[x for x in rows if x['plan']['ready']]
    assert len(full)==live['verified_windows']==live['full_predictions']>0
    assert all(len(x['window'])==len(x['plan']['state_rows'])==8 and not x['plan']['missing_state_indices'] for x in full)
    assert all(x['p'][6]==(30 if x['plan']['jaw_intent'] in ('CLOSE','HOLD') else 55) for x in full)
    status=live.pop('status')[-1]
    live.update(sha=digest(log),inputs_sha=digest(source),status_code=status.split('0x')[-1][:16],
                slave_not_ready='从臂未就绪' in status,opened=sum(x['p'][6]==55 for x in full),
                post=sum(x['plan']['policy_stage']=='post' for x in full))
    ins.pop('tx_before',None)
    return dict(at=datetime.now().astimezone().isoformat(timespec='seconds'),setup=s,installed=ins,
                ui=ui,live=live,tty=serial,mock=read(work/'mock.json')['OBS'],offline=v,
                recent=read(work/'field.json'),code={p.name:digest(p) for p in work.glob('*.py')})
