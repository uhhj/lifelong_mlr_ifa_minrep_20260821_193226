"""Portable verification using summaries. Does not contact the policy console."""
from pathlib import Path
import json,hashlib,statistics,math
d=Path(__file__).resolve().parent
def read(p):return json.loads((d/p).read_bytes())
def review():
    assert __debug__
    a=read('preview.json')
    sample=read('samples.json')
    previous=read('../piper_i2_e15_a23_console_20261219/latency/release.json')
    for f in d.glob('*.py'):compile(f.read_text(encoding='utf8'),f.name,'exec')
    assert a['task']==previous['profile']
    for name,field in [('runner.py','runner'),('ready_predictor.py','after'),('profiles.json','profiles')]:
        assert a['sources'][name]==previous[field]
    assert all(x['commands']==0 for x in a['sessions'])
    assert all(z[3]==0 for z in sample['data'])
    bytes_each=statistics.median(z[1]/z[4] for z in sample['data'])
    buffer,={z[2]for z in sample['data']}
    assert bytes_each==sample['bytes_per_frame']==960 and buffer==212992
    fps=sample['frames_per_second']
    assert abs(fps-sum(z[4]for z in sample['data'])/(sum(z[0]for z in sample['data'])/1000))<fps*.05
    span=1000*buffer/bytes_each/fps
    assert 197<span<200
    print('queue estimate ms',round(span,3))
    for i,s in enumerate(a['sessions']):
        assert (s['header_wait_ms']>span)==(i<2)
        assert (s.get('reason')=='SDK 接收队列丢帧')==(i<2)
        assert (s['predictions']==0)==(i<3)
        print(s['time'],s['header_wait_ms'],s['predictions'],s.get('reason','preview'))
    assert len(sample['simulations'])==6
    for mode,z in sample['simulations']:
        assert not z[0] and z[-1]
        assert z[2]>100 if mode=='cold' else z[2]<.1
    last=a['sessions'][3]
    assert 139000<last['first_ms']<140000 and last['predictions']==5293
    assert last['measured_seconds']==180 and last['after_one_second']==5267
    assert last['latency_ms'][1]<26 and last['interval_ms'][1]<34
    assert all(v['max_before_usb_to_host_ms']>5500 for v in last['cameras'].values())
    g=last['gap']
    assert g['short_windows']==g['over_20ms']==47 and g['distinct_predecessors']==11
    assert g['predecessor_gap_ms'][-1]<50 and g['skew_ms'][0]>20
    assert g['interruption_ms']==last['interval_ms'][-1]
    print('max gap ms',g['interruption_ms'],'skew ms',g['skew_ms'])
    print('PASS, 4 openings, no motion recorded in the audited intervals.')
if __name__=='__main__':review()
