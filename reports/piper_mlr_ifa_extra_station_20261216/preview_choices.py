"""Exercise the same guard-preview entry as the UI. Only heartbeat and close messages."""
from pathlib import Path
import json
import select
import socket
import subprocess
import sys
import time

from prepare_choices import KEYS


def counter(name):
    return int((Path('/sys/class/net/can0/statistics')/(name+'_packets')).read_text())


def observe(panel,key):
    before=[counter(x) for x in ('rx','tx')]
    data=dict(profile=key,camera_pair=False,model_query=False,feedback=False,
              predictions=0,commands=['beat','close'],active=False)
    start=time.monotonic()
    sdk=(panel/'sdk_python').read_text().strip()
    messages=[]
    path=None
    a,b=socket.socketpair(type=socket.SOCK_SEQPACKET)
    with a,b:
        worker=subprocess.Popen([sdk,'-B',str(panel/'runner.py'),'guard-preview',str(b.fileno()),key],
                                cwd=panel,pass_fds=(b.fileno(),),stdin=subprocess.DEVNULL)
        b.close()
        finish=False
        try:
            while time.monotonic()-start < 35 and worker.poll() is None:
                a.sendall(b'{"op":"beat"}')
                if not select.select([a],[],[],.12)[0]:
                    continue
                raw=a.recv(65536)
                if not raw:
                    break
                info=json.loads(raw)
                if info.get('log'):
                    path=panel.parent/'policy_runs'/info['log']
                    data['camera_pair']=True
                if info.get('q') is not None:
                    data['feedback']=True
                    data['feedback_dim']=len(info['q'])
                if info.get('pred') is not None:
                    data['model_query']=True
                    data['predictions']+=1
                    data['ready']=info.get('ready',False)
                msg=info.get('text','')
                if msg and msg not in messages:
                    messages.append(msg)
                if '同期的六轴和夹爪反馈' in msg:
                    data.update(model_query=True,usb_recent='USB 在线' in msg,can_recent='CAN 在线' in msg)
                if info.get('active'):
                    data['active']=True
                    break
                if info.get('done'):
                    finish=True
                    break
                if data['predictions']>=3 or ('同期的六轴和夹爪反馈' in msg and time.monotonic()-start>6):
                    break
                if '起姿超出' in msg and time.monotonic()-start>9:
                    break
                if '等待六轴 CAN' in msg and time.monotonic()-start>12:
                    break
        finally:
            if not finish:
                try:
                    a.sendall(b'{"op":"close"}')
                    end=time.monotonic()+10
                    while time.monotonic()<end and select.select([a],[],[],1)[0]:
                        raw=a.recv(65536)
                        if not raw or json.loads(raw).get('done'):
                            break
                except (OSError,EOFError):
                    pass
    worker.wait(timeout=30)
    data['returncode']=worker.returncode
    data['elapsed_s']=round(time.monotonic()-start,2)
    data['rx_delta']=counter('rx')-before[0]
    data['tx_delta']=counter('tx')-before[1]
    if path and path.exists():
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        data['log_name']=path.name
        data['events']=sorted({v.get('event','') for v in rows})
        data['end']=rows[-1].get('outcome')
        data['detail']=rows[-1].get('detail')
        data['control']=rows[0].get('gripper_control')
        data['archive_preview_steps']=sum(r.get('mode')=='preview' and r.get('event')=='prediction' for r in rows)
        data['write_flags']=sum(bool(r.get('pika_write_sent')) or 'sent' in r for r in rows)
        data['paired_preview']=(path.with_suffix('')/'preview.jpg').is_file()
        assert not any(v.get('event')=='start' or v.get('mode')=='execute' for v in rows)
    data['status']=messages[-4:]
    assert not data['active']
    return data


if __name__=='__main__':
    results={}
    for key in sys.argv[3:] or KEYS:
        record=observe(Path(sys.argv[1]).resolve(),key)
        results[key]=record
        (Path(sys.argv[2])/'live.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(record,ensure_ascii=False),flush=True)
