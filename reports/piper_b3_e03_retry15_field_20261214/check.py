"""Independent arithmetic and consistency checks. No device requests or network."""
from pathlib import Path
import json,math,hashlib
p=Path(__file__).resolve().parent
d=json.loads((p/'evidence.json').read_text(encoding='utf8'))
a,b,c,s=d['runs']
q=d['paired']
v=d['visual']
assert [x['n'] for x in d['runs']]==[108,144,158,358]
assert [x['start'] for x in d['runs']]==['17:16:42','17:18:01','17:19:11','15:19:47']
assert all('已收到从臂 STOP 反馈' in x['end'] for x in [a,b,c])
for run,m in zip([a,b,c],q):
    assert m['frames']==run['n'] and m['gpu']
    assert m['raw_err']==m['sent_err']==m['pre_max']==m['goal_changes']==m['decisions_changed']==0
    assert run['seam_while_closed']==[0]*4
    assert all(len(y)==64 for y in (run['sha256'],run['input_sha256']))
    assert run['post']==m['blocks'][0]['steps'][0]
    assert all(not z['device_gaps'] and z['frames']==z['device_known'] for z in run['cameras'].values())
    assert all(all(abs(u-v-w)<.002 for u,v,w in zip(z['on'],z['off'],z['diff'])) for z in m['blocks'])
assert s['seam_last'][1]==49 and s['seam_while_closed'][-1]==52
assert a['usb'][-1]==[89,15,25.25] and not a['retries'] and b['retries']==[127]
assert c['inputs']==c['n']+1 and c['last_input_width']==-1.117 and '超出绝对范围' in c['end']
assert [x[1] for x in c['usb']]==[55,15]
assert c['first_800'][0]<c['post']
h=c['stalled']
assert h['n']==h['fresh']==56 and h['abs_mA'][1]==1043
assert abs(h['end'][1]-h['start'][1]-1968.01)<.01
move=[round(y-x,3) for x,y in zip(h['start'][4],h['end'][4])]
assert move==[-18.769,-1.27,-13.69]
flips=[z['steps'] for z in q[2]['blocks'] if z['on'][0]<0<z['off'][0]]
assert flips==[[89,96],[97,104],[105,108],[109,116],[117,124],[125,132],[133,140],[157,158]]
assert [z['delta'][0] for z in d['can']['events']]==[16.084,-8.029]
assert all(z['max_span_deg']==[0,0] for z in d['can']['events'])
for x,y in zip(v,d['can']['starts']):
    assert x['start_deg']==y['joints_deg'] and x['led_n']==16 and max(x['static_range_deg'])==0
    assert x['landmarks'][0][:2]==[0,0] and max(x['led_range'][:2])<1
angle=max(max(z)-min(z) for z in zip(*(x['start_deg'] for x in v[:3])))
assert round(angle,3)==.094
px=lambda i,j:math.dist(v[i]['led_xy_count'][:2],v[j]['led_xy_count'][:2])
assert 49<px(0,1)<51 and px(2,3)<1.2
assert len(d['initial'])==10
for path in p.glob('*.py'):compile(path.read_bytes(),str(path),'exec')
print('PASS',sum(z['frames'] for z in q),'GPU steps. Start separation (px)',round(px(0,1),2),round(px(2,3),2),'nominal displacement (mm)',move)
