"""Read-only recheck of public aggregate evidence. No private inputs required."""
from pathlib import Path
import json

here=Path(__file__).resolve().parent
def data(name):
    return json.loads((here/(name+'.json')).read_bytes())
g,r,a,h,d=map(data,['geometry','replay','approach','regions','demos'])
actual=g['samples'][:2]
m7=g['samples'][2]
assert g['train_n']==50 and len(g['samples'])==7
assert len({row['sha256'] for row in g['samples']})==7
assert g['train_close_percentiles'][-1][2]==38.05
assert r['old']!=r['live']
assert a['m7'][0]==dict(length=127,max_rad=0,discrepancies=0,offset_disagreements=0)
assert sum(rec['steps']for rec in actual)==290
turn=0
for i,(v,b)in enumerate(zip(actual,a['continuity'])):
    assert v['stop_confirmed'] and v['outcome']=='aborted'
    assert v['steps']==b['steps']==v['full']
    assert b['irregular_pair_steps']==b['irregular_camera_windows']==[0,0]
    assert b['missing_state']==v['missing_state']==0 and b['usb_values']==[55,5]
    assert b['image_to_send_ms'][-1]<36 and b['history_gap_ms'][-1]<34
    z=r['runs'][str(i)]
    assert z['n']==v['steps'] and not any(z['real_feed_disagreements'])
    assert z['first_close']==v['closure']['index'] and z['index']==v['switch']['index']
    assert abs(v['closure']['seconds']-v['switch']['seconds']-v['before_closure'])<.001
    assert abs(v['closure']['xyz'][2]-v['switch']['xyz'][2]-v['rise_preclose'])<.02
    assert 0.53<v['first_below_10_s']<.55 and v['last_width']<5.1
    assert v['first_raw_sub50']['xyz'][2]>100 and v['first_raw_sub50']['seconds']<v['write_s']
    assert v['close_mm']>v['min_mm']>20 and v['stage_at_close']==6
    assert v['stages'][1][1]>v['switch']['seconds']
    assert v['at_depth']['160']['xyz'][0]>g['at_y']['160'][3][0]
    n=z['last']-z['index']+1
    turn+=n
    assert n==z['chosen']['lift_5']==z['chosen']['n']==v['lift_sent_above_5']
    assert n==a['m7'][i+1]['e15']['turn']['lift_5']==a['m7'][i+1]['m7_given_history']['turn']['down']
    assert a['m7'][i+1]['m7_given_history']['approach']['mean_mm'][0]<0
    assert z['alt1']['lift_5']==0
    assert z['top2_jumps'][0]['p1']>z['top2_jumps'][0]['p2']
    assert z['top2_jumps'][1]['p1']<z['top2_jumps'][1]['p2']
    for name,factor in [('one',1),('five',5)]:
        m=r['ablation'][i][name]
        assert all(vv['n']==n*factor for vv in m.values())
        assert m['0']['lift_5']==m['4']['lift_5']==m['5']['lift_5']==n*factor
        assert m['2']['down']==m['7']['down']==n*factor
    assert all(h[i]['regions'][k]['lift_5']==0 for k in ['top','first6','outside_left_lower'])
    assert h[i]['regions']['reverse_wrist']['lift_5']==5*n
    rise=v['closure']['xyz'][2]-m7['closure']['xyz'][2]
    print('E15',i+1,'rise vs M7 in mm',round(rise,2),'sustained lift windows',n)
assert turn==23
for key in ('0','1','2','4','5','7'):
    print('Mask',key,'lift',sum(x['five'][key]['lift_5']for x in r['ablation']),
          'down',sum(x['five'][key]['down']for x in r['ablation']))
early=a['directions']['early']
assert sum(z['e15']['j6_pos'] for z in early[:2])==51 and sum(z['e15']['n'] for z in early[:2])==56
assert all(z['measured_j6_change']<0 for z in early[2:])
assert sum(x['m7_given_history']['j6_positive']for x in a['m7'][1:])==0
assert sum(z['five']['1']['lift_5']for z in r['ablation'])==77
assert sum(z['one']['1']['lift_5']for z in r['ablation'])==16
assert sum(h[i]['regions']['top']['down']for i in range(2))==110
assert all(d[k]['n']==50 for k in d)
assert sum(d[k]['pred']['lift_5']for k in ['150','160','170'])==1
assert sum(d[k]['with_55']['lift_5']for k in ['150','160','170'])==1
assert d['push']['pred']['lift_5']==40
assert m7['width_700']==9.32
assert sum(r['runs'][str(i)]['approach']['down']for i in range(5,10))==53
print('PASS 2 executed runs / 290 steps / 23 lift windows / 115 matched pairs / 50 demos')
