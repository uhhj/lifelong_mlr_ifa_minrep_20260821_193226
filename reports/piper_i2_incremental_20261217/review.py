"""Offline verification of the published aggregate metrics."""
import json,math
from pathlib import Path
root=Path(__file__).resolve().parent
e=json.loads((root/'evidence.json').read_text(encoding='utf-8'))
assert e['done']['updates']==45700 and e['stage']['demos']==10
assert e['stage']['pairs']==[] and e['stage']['counts']==[0,0,0,4567]
assert e['protocol']['parent']==e['done']['parent']==e['encoder']['parent']
assert e['encoder']['parent']=='ea590e31fb1186788286cec6d23324e1945d946e99bfc5f6b6de0457a215e1d5'
assert e['stored']==math.ceil(4567/2)
assert e['verified']['max_error']<1e-4 and e['audit']['max_error']<1e-4
assert e['audit']['completed_epochs']==100 and e['audit']['sha']==e['done']['final']
rows=e['curve']
assert [r[0]for r in rows]==list(range(1,101))
assert all(r[1]==457*r[0] and r[2]==0 and all(math.isfinite(v)for v in r)for r in rows)
assert min(rows,key=lambda r:r[4])[0]==e['done']['epoch_i2']
assert e['verified']['check']['epoch100']['epoch']==100
assert e['verified']['check']['lowest_i2_val']['epoch']==e['done']['epoch_i2']
for name,item in e['verified']['check'].items():
    v=item['val']
    assert [v[k]['n'] for k in ['B1','I1','B3','I2']]==[1542,1436,1414,3408]
    assert sum(v[k]['n']for k in v)==7800
    t=e['switches'][name]
    assert item['epoch']==t['epoch']
    for task,a in v.items():
        assert a['mae']>=0 and 0<=a['jaw_agree']<=1
        b=t['metrics'][task]
        assert abs(a['nll']-b['nll'])<.0002+abs(a['nll'])*1.e-5
        assert b['timing']['n']==b['open']['n']+b['close']['n']
        for key in ['mae','nll','jaw_agree']:
            assert abs(a[key]-e['verified']['check']['base']['val'][task][key]-item['delta'][task][key])<1.e-7
    print(name,item['epoch'],v['I2']['nll'],v['I2']['mae'],v['I2']['jaw_agree'],t['metrics']['I2']['timing']['hit200'])
print('I2 validation minimum MAE epoch',min(rows,key=lambda r:r[5])[0])

cup=json.loads((root/'cup_label.json').read_text(encoding='utf-8'))
assert cup['other_unchanged'] and cup['before']!=cup['after'] and cup['reopened']
assert cup['new']==cup['widget']['description']=='从中间盘子夹起杯子，放入右边盘子'
assert cup['widget']['task']=='I3' and cup['widget']['count']==6
print('I3 label checked')
