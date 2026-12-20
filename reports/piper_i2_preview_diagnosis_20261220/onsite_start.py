"""Summarize the first operator confirmation that followed the fixed preview interval."""
from pathlib import Path
import json,hashlib,sys
def observe(path):
    h=hashlib.sha256()
    events=[]
    count=0
    with path.open('rb') as fd:
        for line in fd:
            h.update(line)
            x=json.loads(line)
            if x['event']!='prediction':
                events.append(x)
            elif x['mode']=='execute':
                count+=int(bool(x.get('sent')))
            elif events[-1]['event']=='start_confirmed' and x['stamp']>=events[-1]['mono_ns']:
                if 'sample' not in events[-1]:
                    events[-1]['sample']=x
    assert [x['event']for x in events]==['preview','start_clicked','start_confirmed','start','end']
    pre,clk,ok,started,end=events
    assert pre['task']=='I2-MLR-IFA-E15-A23-20261218'
    ms=lambda t:round((t-ok['mono_ns'])/1e6,4)
    item=ok['sample']
    assert item['full'] and item['mode']=='preview'
    return dict(task=pre['task'],log_sha256=h.hexdigest(),confirmed_after_preview_ms=-ms(pre['mono_ns']),
                frame_ms=ms(item['stamp']),receipt_ms=ms(item['mono_ns']),start_ms=ms(started['mono_ns']),
                execution_to_end_ms=round((end['mono_ns']-started['mono_ns'])/1e6,4),
                entries_with_commands=count,outcome=end['outcome'],stop_feedback='已收到从臂 STOP 反馈' in end['detail'],
                usb_disable_requested='已发送 Pika USB 失能请求' in end['detail'])
def review(result):
    assert result['confirmed_after_preview_ms']>320000
    assert 0<result['frame_ms']<result['receipt_ms']<result['start_ms']<150
    assert result['entries_with_commands']==148 and result['outcome']=='aborted'
    assert result['stop_feedback'] and result['usb_disable_requested']
if __name__=='__main__':
    r=json.loads(Path(__file__).with_name('onsite_start.json').read_bytes())
    review(r)
    if len(sys.argv)>1:assert observe(Path(sys.argv[1]))==r
    print('PASS',r['receipt_ms'],r['start_ms'],r['outcome'])
